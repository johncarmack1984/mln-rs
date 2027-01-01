//! The runner's maps: unified `mln_engine` maps, each drawn into an offscreen
//! target synchronously on the runner's thread.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use mln_engine::camera::{
    AnimationOptions, BearingLimit, CameraProjection, CameraSettingsOptions, CameraUpdate, CameraUpdateMode,
    LogicalExtent, PitchLimit, TileOptions, ViewportOptions,
};
use mln_engine::exec::pool::Pool;
use mln_engine::geo::EdgeInsets;
use mln_engine::map::MapEvent;
use mln_engine::query::{RenderedQueryGeometry, RenderedQueryOptions};
use mln_engine::resources::{ResourceProvider, ResourceRequest};
use mln_engine::storage::{FileSource, Request};
use mln_engine::target::{BackendType, DemandMode, Device, DeviceOptions, FrameDisposition};
use mln_engine::tile::feature::Feature;
use mln_engine::{Context, ContextOptions, FeatureStateSelector, Map, MapOptions, MapTarget, Registry, RenderMode};
use mln_style::bitmap::PremultipliedImage;
use mln_style::conversion::{Convertible, convert};
use mln_style::error::{Error, ErrorKind};
use mln_style::feature::Identifier;
use mln_style::geo::LatLng;
use mln_style::time::Instant;

use crate::file_source::{AssetFileSource, asset_path};
use crate::manifest::LevelOfDetail;
use crate::operations::{Camera, FeatureSelector, Operation, StyleSource};
use crate::options::{MapMode, Query, TerrainSkirtLength, TestOptions};
use crate::test_map::{MapConfig, MapError, MapFactory, TestMap, TileId};
use crate::watchdog;

/// The device that the runner, the benchmarks and the tests of the crates
/// that run render tests render on: the backend that `MLN_RENDER_BACKEND`
/// names, or WebGPU. `gl` names OpenGL ES, and `gl-desktop` desktop OpenGL.
///
/// # Errors
///
/// For a name that `MLN_RENDER_BACKEND` doesn't know, and as
/// [`Device::with_backend`] fails.
pub fn harness_device() -> Result<Device, Error> {
    let (backend, options) =
        mln_engine::target::backend_from_env()?.unwrap_or((BackendType::WebGPU, DeviceOptions::default()));
    Device::with_backend(backend, options)
}

/// The maps of `registry`'s layer and source types, sharing one
/// [`harness_device`] across tests and replacing it if lost.
pub fn factory(registry: Arc<Registry>) -> MapFactory {
    // The asset file source reads the tests' files on these threads.
    let pool = Pool::new(4);
    let cached: Arc<parking_lot::Mutex<Option<Device>>> = Arc::default();
    Box::new(move |config: &MapConfig| {
        let existing = {
            let mut slot = cached.lock();
            if slot.as_ref().is_some_and(|device| device.lost().is_some()) {
                *slot = None;
            }
            slot.clone()
        };
        let device = if let Some(device) = existing {
            device
        } else {
            watchdog::doing(Some("while creating the graphics device"));
            let created = harness_device();
            watchdog::check_deadline();
            let created = created.map_err(Error::into_message)?;
            *cached.lock() = Some(created.clone());
            created
        };
        Ok(Box::new(EngineMap::new(&registry, config, &pool, &device, Arc::clone(&cached))?))
    })
}

/// How many frames in a row a continuous map draws with nothing loading
/// between them, short of showing its view loaded, before it fails.
const STALLED_FRAMES: u32 = 3;

/// The test's view of an engine error.
fn map_error(error: Error) -> MapError {
    match error.kind() {
        ErrorKind::InvalidArgument => MapError::Invalid(error.into_message()),
        ErrorKind::Unsupported => MapError::Unsupported(error.into_message()),
        _ => MapError::Failed(error.into_message()),
    }
}

/// Serves the context's requests from the test's assets.
struct Provider {
    file_source: Arc<dyn FileSource>,
}

impl ResourceProvider for Provider {
    fn request(&self, request: ResourceRequest) {
        let resource = request.resource().clone();
        // The file source's first answer answers the context's request.
        let answering = Arc::new(parking_lot::Mutex::new(None::<ResourceRequest>));
        let answer = Arc::clone(&answering);
        let (handle, responder) = Request::once(move |response| {
            let request = answer.lock().take();
            if let Some(request) = request {
                let _ = request.respond(response);
            }
        });
        // The context's cancellation cancels the file source's request.
        if request.on_cancel(move || drop(handle)).is_err() {
            return;
        }
        *answering.lock() = Some(request);
        self.file_source.load(&resource, responder);
    }
}

/// A unified engine map drawn into an offscreen target on the runner's thread.
struct EngineMap {
    map: Map,
    /// Shared device cache from [`factory`], cleared if this map loses its target.
    shared_device: Arc<parking_lot::Mutex<Option<Device>>>,
    /// Wakes the runner when background style, tile, or pool work arrives.
    signal: Arc<(parking_lot::Mutex<bool>, parking_lot::Condvar)>,
    /// A continuous map's pool without threads, which runs its background
    /// work on this thread, and how many times work arrived on it.
    local: Option<(Pool, Arc<AtomicU64>)>,
    /// The directories of the test's assets, which images load from.
    assets: Vec<std::path::PathBuf>,
    pixel_ratio: f32,
    /// Why the last style failed to load, which the next render reports: the
    /// map keeps the style before.
    style_error: Option<String>,
    /// The time a continuous map's frame clock holds, which only the test's
    /// timed waits move.
    clock: Option<Instant>,
    /// Whose level of detail the test's expected images show.
    level_of_detail: LevelOfDetail,
}

impl EngineMap {
    fn new(
        registry: &Arc<Registry>,
        config: &MapConfig,
        pool: &Pool,
        device: &Device,
        shared_device: Arc<parking_lot::Mutex<Option<Device>>>,
    ) -> Result<Self, String> {
        let signal: Arc<(parking_lot::Mutex<bool>, parking_lot::Condvar)> = Arc::default();
        let continuous = config.map_mode == MapMode::Continuous;
        // A continuous map's background work runs on this thread, between
        // its frames, so that what each frame shows doesn't depend on how
        // the work's threads ran.
        let local = continuous.then(|| {
            let (local, arrivals) = (Pool::local(), Arc::new(AtomicU64::new(0)));
            let (counter, wake) = (Arc::clone(&arrivals), Arc::clone(&signal));
            local.set_waker(Some(Arc::new(move || {
                counter.fetch_add(1, Ordering::SeqCst);
                *wake.0.lock() = true;
                wake.1.notify_all();
            })));
            (local, arrivals)
        });
        let context = if let Some((local, _)) = &local {
            let file_source = Arc::new(AssetFileSource::new(config.assets.clone(), local.clone()));
            Context::with_pool_and_file_source(Arc::clone(registry), local.clone(), file_source)
        } else {
            let context = Context::with_registry(&ContextOptions::default(), Arc::clone(registry))
                .map_err(|e| format!("a context: {}", e.message()))?;
            let file_source: Arc<dyn FileSource> = Arc::new(AssetFileSource::new(config.assets.clone(), pool.clone()));
            context.set_resource_provider(Provider { file_source });
            context
        };
        // The codec's worker instances run on threads of their own, so a
        // continuous map's tile workers stay on its pool.
        let codec = if continuous { 0 } else { config.tile_worker_codec };
        context.set_tile_worker_instances(codec);

        let options = MapOptions {
            map_mode: match config.map_mode {
                MapMode::Continuous => mln_engine::map::MapMode::Continuous,
                MapMode::Static => mln_engine::map::MapMode::Static,
                MapMode::Tile => mln_engine::map::MapMode::Tile,
            },
            size: config.size,
            scale_factor: f64::from(config.pixel_ratio),
            antialiasing_sample_count: config.antialiasing_sample_count,
            cross_source_collisions: config.cross_source_collisions,
            fade_duration: Some(config.fade_duration),
            terrain: mln_engine::map::TerrainOptions {
                skirt_length: match config.terrain_skirt_length {
                    TerrainSkirtLength::Auto => mln_engine::map::TerrainSkirtLength::Auto,
                    TerrainSkirtLength::None => mln_engine::map::TerrainSkirtLength::None,
                },
                ..Default::default()
            },
            // The expected images draw every glyph from the styles' glyph
            // PBFs.
            system_fonts: false,
            local_ideographs: false,
            // The suite's video tests compare the video's first frame.
            video_players: Some(crate::video::players()),
            ..MapOptions::default()
        };
        watchdog::doing(Some("while creating the map"));
        let mut map = context.create_map(options).map_err(|e| format!("a map: {}", e.message()))?;
        let wake = Arc::clone(&signal);
        map.set_waker(Some(Arc::new(move || {
            *wake.0.lock() = true;
            wake.1.notify_all();
        })));
        watchdog::doing(Some("while attaching the map's render target"));
        if let Err(error) = map.set_target(MapTarget::Offscreen { size: config.size, device: Some(device.clone()) }) {
            // Evict a cached device that failed to accept a target so the next
            // test creates a fresh one.
            *shared_device.lock() = None;
            return Err(format!("a render target: {}", error.message()));
        }
        // Style-spec render tests expect unconstrained bearing and a fixed
        // pitch ceiling (60° unless the test overrides it).
        watchdog::doing(Some("while setting the map's bounds"));
        let bounds = CameraSettingsOptions {
            max_pitch: Some(PitchLimit::Fixed(config.max_pitch.unwrap_or(60.0))),
            bearing: Some(BearingLimit::Free),
            elasticity: Some(mln_engine::camera::CameraElasticity::NONE),
            detents: Some(mln_engine::camera::CameraDetents::NONE),
            max_zoom: config.max_zoom,
            ..Default::default()
        };
        map.set_camera_settings(&bounds).map_err(Error::into_message)?;
        watchdog::doing(None);
        let clock = continuous.then(Instant::now);
        if let Some(clock) = clock {
            map.hold_frame_clock(clock);
        }
        Ok(EngineMap {
            map,
            shared_device,
            signal,
            local,
            assets: config.assets.clone(),
            pixel_ratio: config.pixel_ratio,
            style_error: None,
            clock,
            level_of_detail: LevelOfDetail::default(),
        })
    }

    fn clear_wake(&self) {
        *self.signal.0.lock() = false;
    }

    fn wait_wake(&self, limit: Duration) {
        let (woken, changed) = &*self.signal;
        let mut woken = woken.lock();
        if !*woken {
            changed.wait_for(&mut woken, limit);
        }
        *woken = false;
    }

    /// How many times work arrived on a continuous map's local pool.
    fn arrivals(&self) -> u64 {
        self.local.as_ref().map_or(0, |(_, arrivals)| arrivals.load(Ordering::SeqCst))
    }

    /// Runs a continuous map's local pool and drains resulting events until no
    /// new pool work arrives: the next frame then has everything the frames
    /// before it asked for, and the map loads in the same steps on every run.
    fn settle(&mut self) {
        let Some((pool, arrivals)) = &self.local else {
            return;
        };
        let pool = pool.clone();
        let arrivals = Arc::clone(arrivals);
        loop {
            watchdog::check_deadline();
            let before = arrivals.load(Ordering::SeqCst);
            pool.run_all();
            self.map.process_events();
            if arrivals.load(Ordering::SeqCst) == before {
                return;
            }
        }
    }

    /// Requests and drives a still image until it completes or fails.
    fn draw_still_image(&mut self) -> Result<(), Error> {
        self.map.request_still_image()?;
        loop {
            watchdog::check_deadline();
            self.clear_wake();
            self.map.process_events();
            if let Some(result) = self.map.take_still_image() {
                return result;
            }
            let _ = self.map.render(DemandMode::Force)?;
            self.map.process_events();
            if let Some(result) = self.map.take_still_image() {
                return result;
            }
            if self.map.pending_still_image().is_none() {
                return Err(Error::failed("the still image request ended without a result"));
            }
            if self.map.has_pending_update() {
                continue;
            }
            self.wait_wake(watchdog::remaining().unwrap_or(Duration::MAX).min(Duration::from_millis(50)));
        }
    }

    /// Draws frames of the continuous map at its clock's time until one
    /// shows the view loaded. Fails once the view stops loading short of
    /// that, as when a resource it needs failed.
    fn draw_loaded_frame(&mut self) -> Result<(), Error> {
        // An update at the clock's time, though nothing else changed.
        self.map.request_repaint()?;
        let (mut loaded, mut idle_frames) = (self.arrivals(), 0);
        loop {
            watchdog::check_deadline();
            self.settle();
            // Work that arrived while the last frame drew counts too.
            if self.arrivals() != loaded {
                (loaded, idle_frames) = (self.arrivals(), 0);
            } else if idle_frames == STALLED_FRAMES {
                return Err(Error::invalid_state("The view stopped loading before all of it showed"));
            } else {
                idle_frames += 1;
            }
            let frame = self.map.render(DemandMode::Force)?;
            if frame.disposition != FrameDisposition::Rendered {
                return Err(Error::invalid_state(format!("The frame wasn't drawn: {:?}", frame.disposition)));
            }
            if frame.mode == RenderMode::Full {
                return Ok(());
            }
        }
    }

    /// Loads a style from `url` and waits for `StyleLoaded` or `LoadingFailed`.
    fn load_style_url(&mut self, url: &str) -> Result<(), String> {
        let _ = self.map.drain_events();
        self.map.set_style_url(url);
        loop {
            watchdog::check_deadline();
            self.clear_wake();
            if let Some((pool, _)) = &self.local {
                pool.run_all();
            }
            for event in self.map.drain_events() {
                match event {
                    MapEvent::StyleLoaded => return Ok(()),
                    MapEvent::LoadingFailed(error) => return Err(error.message().to_owned()),
                    _ => {}
                }
            }
            self.wait_wake(watchdog::remaining().unwrap_or(Duration::MAX).min(Duration::from_millis(50)));
        }
    }

    /// Sets the viewport's padding at once, keeping the center: the
    /// shared tests' padding is a visible area with the center in its middle.
    fn set_padding(&mut self, padding: EdgeInsets) {
        self.map.set_viewport_options(&ViewportOptions { padding: Some(padding), ..Default::default() });
    }

    fn set_layer_property(&mut self, layer: &str, name: &str, value: &str) -> Result<(), MapError> {
        self.map.set_style_layer_property(layer, name, value).map_err(map_error)
    }

    fn add_image(&mut self, name: &str, path: &str, pixel_ratio: f32, sdf: bool) -> Result<(), MapError> {
        let file = asset_path(&self.assets, &format!("local://{path}"))
            .ok_or_else(|| MapError::Failed(format!("No asset of the test has {path}")))?;
        let png = std::fs::read(&file).map_err(|e| MapError::Failed(format!("{}: {e}", file.display())))?;
        let image = mln_engine::image::decode_image(&png).map_err(|e| MapError::Failed(format!("{path}: {e}")))?;
        let image = mln_style::image::StyleImage::new(
            name.to_owned(),
            image,
            pixel_ratio,
            sdf,
            Vec::new(),
            Vec::new(),
            None,
            None,
            None,
        )
        .map_err(|e| MapError::Invalid(e.to_string()))?;
        self.map.set_style_image(image).map_err(map_error)
    }

    /// The feature state operations need the source loaded, so they render
    /// first.
    fn feature_state(&mut self, operation: &Operation) -> Result<(), MapError> {
        self.render()?;
        match operation {
            Operation::SetFeatureState { feature, state } => {
                let state = state.iter().map(|(key, value)| (key.clone(), value.clone())).collect();
                self.map.set_feature_state(&selector(feature, None), state).map(drop).map_err(map_error)
            }
            Operation::GetFeatureState(feature) => {
                self.map.feature_state(&selector(feature, None)).map(drop).map_err(map_error)
            }
            Operation::RemoveFeatureState { feature, key } => {
                self.map.remove_feature_state(&selector(feature, key.clone())).map(drop).map_err(map_error)
            }
            _ => unreachable!("not a feature state operation"),
        }
    }
}

fn engine_camera(camera: &Camera) -> mln_engine::camera::CameraOptions {
    mln_engine::camera::CameraOptions {
        center: camera.center,
        center_altitude: camera.center_altitude,
        zoom: camera.zoom,
        bearing: camera.bearing,
        pitch: camera.pitch,
        roll: camera.roll,
        fov: camera.fov,
        ..Default::default()
    }
}

fn selector(feature: &FeatureSelector, state_key: Option<String>) -> FeatureStateSelector {
    FeatureStateSelector {
        source_id: feature.source.clone(),
        source_layer_id: feature.source_layer.clone(),
        feature_id: feature.id.clone().map(Identifier::String),
        state_key,
    }
}

impl EngineMap {
    /// Sets the map's zoom tolerance to the level of detail of GL JS, which
    /// drew the expected images of a suite that shows GL JS's
    /// ([`LevelOfDetail::GlJs`]). GL JS loads every tile at the zoom
    /// its size on screen calls for (a tolerance of 0) over terrain, on the
    /// globe, and on a flat map whose view reaches past 78.5 degrees from
    /// straight down or is pitched past 60. Any other view it loads at one
    /// zoom, which no tolerance is too large for.
    fn match_expected_level_of_detail(&mut self) {
        let camera = self.map.camera();
        let terrain = self.map.style_root_property("terrain").is_ok_and(|terrain| terrain.is_some());
        let one_zoom_pitch = (78.5 - camera.fov / 2.0).clamp(0.0, 60.0);
        let by_size = terrain || self.map.snapshot().globe_rendering || camera.pitch > one_zoom_pitch;
        let tolerance = if by_size { 0.0 } else { f64::INFINITY };
        self.map.set_tile_options(&TileOptions { lod_zoom_tolerance: Some(tolerance), ..Default::default() });
    }
}

impl TestMap for EngineMap {
    fn reset(&mut self, options: &TestOptions, style: &str) -> Result<(), MapError> {
        watchdog::doing(Some("while resetting the map for the test"));
        self.map.clear_data();
        // A test that sets the level of detail leaves the map to the next one.
        self.level_of_detail = options.level_of_detail;
        self.map.set_tile_options(&TileOptions {
            lod_zoom_tolerance: Some(mln_engine::tile_store::DEFAULT_ZOOM_TOLERANCE),
            lod_zoom_shift: Some(0.0),
            ..Default::default()
        });
        let extent = LogicalExtent { size: options.size, scale_factor: f64::from(self.pixel_ratio) };
        self.map.resize(extent).map_err(map_error)?;
        let camera_projection = if options.axonometric {
            // Legacy suite metadata gives clip-space skews (`x_skew`, `y_skew`, y up);
            // convert to screen pixels per pixel of height (x right, y down) at the
            // default FOV and test viewport aspect ratio.
            let half_tan = (mln_engine::camera::constants::DEFAULT_FOV * 0.5).tan();
            let aspect = f64::from(options.size.width) / f64::from(options.size.height);
            CameraProjection::oblique(options.x_skew * aspect * half_tan, -options.y_skew * half_tan)
        } else {
            CameraProjection::Perspective
        };
        // A test that pads the viewport or unclamps the center leaves the map
        // to the next one.
        self.map.set_viewport_options(&ViewportOptions {
            padding: Some(EdgeInsets::default()),
            center_clamped_to_ground: Some(true),
            camera_projection: Some(camera_projection),
            ..Default::default()
        });
        watchdog::doing(Some("while loading the test's style"));
        let loaded = self.map.set_style_json(style);
        self.map.process_events();
        watchdog::doing(None);
        self.style_error = loaded.err().map(|e| e.message().to_owned());
        Ok(())
    }

    fn default_camera(&mut self) -> Result<Camera, MapError> {
        let root = |name: &str| -> Result<Option<mln_wire::json::Value>, MapError> {
            let json = self.map.style_root_property(name).map_err(map_error)?;
            Ok(json.and_then(|json| mln_wire::json::parse_str(&json).ok()))
        };
        // A missing or invalid member is its default, as the style parser
        // reads it.
        let center = root("center")?
            .and_then(|value| {
                let mut error = mln_style::conversion::Error::default();
                convert::<LatLng>(&Convertible::from(&value), &mut error)
            })
            .unwrap_or_default();
        let number = |name: &str| -> Result<f64, MapError> {
            Ok(root(name)?.as_ref().and_then(mln_wire::json::Value::as_f64).unwrap_or_default())
        };
        Ok(Camera {
            center: Some(center),
            center_altitude: Some(number("centerAltitude")?),
            zoom: Some(number("zoom")?),
            bearing: Some(number("bearing")?),
            pitch: Some(number("pitch")?),
            roll: Some(number("roll")?),
            fov: None,
        })
    }

    fn apply(&mut self, operation: &Operation) -> Result<(), MapError> {
        match operation {
            Operation::Wait(duration) => {
                if let (Some(clock), Some(duration)) = (self.clock, duration) {
                    // What changed before the wait shows from now, and the
                    // wait runs on from there, as GL JS's map keeps drawing
                    // while it waits.
                    self.render()?;
                    self.clock = Some(clock + *duration);
                    self.map.hold_frame_clock(clock + *duration);
                }
                self.render().map(drop)
            }
            Operation::Idle => self.render().map(drop),
            // A still image waits for all it shows, so the sleep changes
            // nothing in it; a continuous map's time is its held clock,
            // which the sleep moves on without drawing.
            Operation::Sleep(duration) => {
                if let Some(clock) = self.clock {
                    self.clock = Some(clock + *duration);
                    self.map.hold_frame_clock(clock + *duration);
                }
                Ok(())
            }
            Operation::AddImage { name, path, pixel_ratio, sdf } => self.add_image(name, path, *pixel_ratio, *sdf),
            Operation::RemoveImage(name) => match self.map.remove_style_image(name) {
                Err(error) if error.kind() != ErrorKind::NotFound => Err(map_error(error)),
                _ => Ok(()),
            },
            Operation::SetStyle(source) => {
                watchdog::doing(Some("while loading the style of a setStyle operation"));
                let loaded = match source {
                    StyleSource::Url(url) => self.load_style_url(url),
                    StyleSource::Json(json) => {
                        let result = self.map.set_style_json(json).map_err(|e| e.message().to_owned());
                        self.map.process_events();
                        result
                    }
                };
                watchdog::doing(None);
                self.style_error = loaded.err();
                Ok(())
            }
            Operation::Camera(camera) => {
                let update = CameraUpdate {
                    mode: CameraUpdateMode::Jump,
                    camera: engine_camera(camera),
                    ..CameraUpdate::default()
                };
                self.map.update_camera(&update);
                Ok(())
            }
            Operation::SetPadding(padding) => {
                self.set_padding(*padding);
                Ok(())
            }
            Operation::EaseTo { camera, padding, duration } => {
                if let Some(padding) = padding {
                    self.set_padding(*padding);
                }
                let update = CameraUpdate {
                    mode: CameraUpdateMode::Ease,
                    camera: engine_camera(camera),
                    // GL JS's easeTo eases with this curve by default.
                    animation: AnimationOptions {
                        duration: Some(*duration),
                        easing: Some(mln_style::unitbezier::UnitBezier::new(0.25, 0.1, 0.25, 1.0)),
                        ..AnimationOptions::default()
                    },
                    ..CameraUpdate::default()
                };
                self.map.update_camera(&update);
                Ok(())
            }
            Operation::SetCenterClampedToGround(clamped) => {
                self.map.set_viewport_options(&ViewportOptions {
                    center_clamped_to_ground: Some(*clamped),
                    ..Default::default()
                });
                Ok(())
            }
            Operation::SetFilter { layer, filter } => self.set_layer_property(layer, "filter", &filter.to_string()),
            Operation::SetLayerZoomRange { layer, min, max } => {
                self.set_layer_property(layer, "minzoom", &min.to_string())?;
                self.set_layer_property(layer, "maxzoom", &max.to_string())
            }
            Operation::SetLayerProperty { layer, name, value } => {
                self.set_layer_property(layer, name, &value.to_string())
            }
            Operation::SetLight(light) => {
                self.map.set_style_root_property("light", &light.to_string()).map_err(map_error)
            }
            Operation::SetTerrain(terrain) => {
                self.map.set_style_root_property("terrain", &terrain.to_string()).map_err(map_error)
            }
            Operation::AddLayer { layer, before } => {
                self.map.add_style_layer_json(&layer.to_string(), before.as_deref()).map_err(map_error)
            }
            Operation::RemoveLayer(id) => self.map.remove_style_layer(id).map_err(map_error),
            Operation::AddSource { id, source } => {
                self.map.add_style_source_json(id, &source.to_string()).map_err(map_error)
            }
            Operation::RemoveSource(id) => self.map.remove_style_source(id).map_err(map_error),
            Operation::SetGlobalStateProperty { name, value } => {
                self.map.set_global_state_property(name, &value.to_string()).map_err(map_error)
            }
            Operation::SetFeatureState { .. }
            | Operation::GetFeatureState(_)
            | Operation::RemoveFeatureState { .. } => self.feature_state(operation),
            Operation::SetTileLodZoomShift(shift) => {
                self.map.set_tile_options(&TileOptions { lod_zoom_shift: Some(*shift), ..Default::default() });
                Ok(())
            }
            Operation::Resize(size) => {
                let extent = LogicalExtent { size: *size, scale_factor: f64::from(self.pixel_ratio) };
                self.map.resize(extent).map_err(map_error)
            }
        }
    }

    fn render(&mut self) -> Result<PremultipliedImage, MapError> {
        if let Some(error) = &self.style_error {
            return Err(MapError::Failed(error.clone()));
        }
        if self.level_of_detail == LevelOfDetail::GlJs {
            self.match_expected_level_of_detail();
        }
        let drawn = if self.clock.is_some() {
            watchdog::doing(Some("while drawing frames until the view loaded"));
            self.draw_loaded_frame()
        } else {
            watchdog::doing(Some("while drawing the still image"));
            self.draw_still_image()
        };
        let image = drawn.and_then(|()| {
            watchdog::doing(Some("while reading back the drawn image"));
            self.map.read_pixels()
        });
        watchdog::doing(None);
        image.map_err(|error| {
            if !self.map.has_target() {
                // The target was abandoned after a device loss; drop the shared
                // device so the next test creates a fresh one, and panic so the
                // runner drops this map.
                *self.shared_device.lock() = None;
                panic!("{}", error.message());
            }
            MapError::Failed(error.into_message())
        })
    }

    fn tile_cover(&mut self, camera: &Camera, zoom: u8) -> Result<Vec<TileId>, MapError> {
        let bounds = self.map.lat_lng_bounds_for_camera_unwrapped(&engine_camera(camera)).map_err(map_error)?;
        if bounds.is_empty()
            || bounds.south() > mln_style::constants::LATITUDE_MAX
            || bounds.north() < -mln_style::constants::LATITUDE_MAX
        {
            return Ok(Vec::new());
        }
        let world_box = mln_style::crs::MERCATOR.lng_lat_box_to_world_box(&bounds);
        let range = mln_engine::tile::tile_range::TileRange::from_world_box_for(
            &mln_style::crs::MERCATOR,
            &world_box,
            zoom,
            zoom,
        );
        let mut tiles = Vec::new();
        range.for_each_at_zoom(zoom, |id| tiles.push(TileId { z: id.z, x: id.x, y: id.y }));
        Ok(tiles)
    }

    fn padding(&mut self) -> Result<EdgeInsets, MapError> {
        Ok(self.map.snapshot().view.viewport.padding)
    }

    fn query(&mut self, query: &Query) -> Result<Vec<Feature>, MapError> {
        let filter = match &query.filter {
            Some(json) => {
                let wire =
                    mln_wire::json::parse_str(&json.to_string()).map_err(|e| MapError::Invalid(e.to_string()))?;
                let mut error = mln_style::conversion::Error::default();
                let functions = self.map.registry().functions();
                let filter = mln_style::filter::convert_filter(&Convertible::from(&wire), functions, &mut error);
                Some(filter.ok_or(MapError::Invalid(error.message))?)
            }
            None => None,
        };
        let options = RenderedQueryOptions::new(query.layers.clone(), filter);
        let geometry = match query.geometry.points() {
            (point, None) => RenderedQueryGeometry::Point(point),
            (min, Some(max)) => RenderedQueryGeometry::Box { min, max },
        };
        self.map.query_rendered_features(&geometry, &options).map_err(map_error)
    }

    fn dump_debug_logs(&mut self) {
        self.map.dump_debug_logs();
    }
}
