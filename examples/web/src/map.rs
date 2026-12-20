//! The map in a Web Worker of its own: a single-owner `mln_engine::Map` on an
//! `mln_engine::Context` that presents to the page's canvas (an
//! `OffscreenCanvas`), with the browser's WebGPU or, in the `webgl` build of
//! the module, its WebGL2. Its tile workers are in other Web Workers, and the
//! page's input moves it through a gesture recognizer
//! (`mln_engine::gestures`). A Web Worker can run several, each with a context
//! of its own, as the page's style picker does for its previews
//! (web/preview-worker.ts).
//!
//! Background fetches and local pool jobs run on this Web Worker's one thread
//! in the slices of `mln_engine::web::pump`, while map commands and frame
//! rendering execute directly on the worker thread. The page's animation
//! frames step gestures, drain map events, and render when the map has
//! something new to draw. The page asks for animation frames only while the
//! map has work for them (`WebMap::next_frame`), and again when the map wakes
//! it (`WebMap::set_wake`).

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use mln_builtins::sources::video::{VideoHost, WebPlayers};
use mln_engine::camera::{
    AnimationOptions, BearingLimit, CameraFitArea, CameraOptions, CameraSettingsOptions, CameraUpdate,
    CameraUpdateMode, GesturePhase, GlobePanMode, LogicalExtent, PitchLimit,
};
use mln_engine::geo::ScreenCoordinate;
use mln_engine::gestures::{
    DragAction, GestureCamera, GestureEvent, GestureRecognizer, Input, Modes, NextTick, PointerFlags, PointerKind,
};
use mln_engine::map::{CameraChange, CameraChangeSource, MapEvent};
use mln_engine::query::{RenderedQueryGeometry, RenderedQueryOptions};
use mln_engine::target::{DemandMode, FrameDisposition, Surface};
use mln_engine::web::{pump, shaper};
use mln_engine::{Context, ContextOptions, Map, MapOptions, MapTarget};
use mln_example_common::lab::{
    BearingLimitPreset, ControlValue, Inspection, Lab, LabEffect, LiveCamera, MapPopup, PitchLimitPreset, QueryHit,
    TapEvent, apply_follow_anchors,
};
use mln_example_common::style::{Terrain, add_terrain, set_projection, style_projection_is_geographic};
use mln_example_common::{IS_OPEN_NOW_EXPRESSION, PluginHandles};
use mln_style::bitmap::PremultipliedImage;
use mln_style::error::{Error, ErrorKind};
use mln_style::geo::{LatLng, WrapMode};
use mln_style::hash::HashMap;
use mln_style::image::StyleImage;
use mln_style::size::Size;
use mln_style::time::Instant;
use serde::Serialize;
use wasm_bindgen::prelude::*;

#[cfg(feature = "gpu-check")]
use crate::gpu_check::GpuCheck;
use crate::js_error;

/// Hands this instance's fetches the responses its Web Worker fetched ahead
/// (web/map-worker.ts): `take(url)` returns a promise of the response
/// fetched for exactly `url`, once, or undefined
/// (`ContextOptions::fetch_preloads`).
#[wasm_bindgen]
pub fn set_preloads(take: js_sys::Function) {
    PRELOADS.with(|preloads| *preloads.borrow_mut() = Some(take));
}

thread_local! {
    /// What `set_preloads` set, for the contexts made after.
    #[expect(clippy::disallowed_types, reason = "thread-local !Send JS callback on single-threaded wasm32")]
    static PRELOADS: std::cell::RefCell<Option<js_sys::Function>> = const { std::cell::RefCell::new(None) };
    /// The `wake` of each of this Web Worker's maps that has one, by the
    /// map's `wake_key` (`WebMap::set_wake`).
    #[expect(clippy::disallowed_types, reason = "thread-local !Send JS callback on single-threaded wasm32")]
    static ON_WAKE: std::cell::RefCell<HashMap<u64, js_sys::Function>> = std::cell::RefCell::default();
    /// The `wake_key` of the last map made.
    static WAKE_KEYS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// How many phases `WebMap::frame_timings` reports.
const PHASES: usize = 3;

/// Host-side effects serialized back to `map-worker.ts` (and on to `main.ts`
/// or the tile workers).
#[derive(Serialize)]
#[serde(tag = "type", rename_all = "camelCase")]
enum WebLabHostEffect {
    Hover { popup: Option<MapPopup> },
    SyncClock { unix_seconds: f64 },
    FetchJson { request_id: u64, url: String },
    LoadStyleImage { probe: &'static str, id: &'static str, file: &'static str },
    LoadCatalogStyle { key: String },
    RestoreCatalogStyle,
    ProbeStyleDark { dark: bool },
    Projection { projection: Option<String> },
    FreeBearing { on: bool },
}

/// A continuous map in an `OffscreenCanvas`, in the Web Worker that runs it
/// (web/map-worker.ts).
#[wasm_bindgen]
pub struct WebMap {
    // Dropped first, before `_context`, so the map tears down its GPU target
    // while the shared context is still alive.
    gestures: GestureRecognizer<Map>,
    _context: Context,
    handles: PluginHandles,
    /// The map finished loading its style and resources.
    loaded: bool,
    /// A style document loaded since the last frame, which takes the
    /// page's terrain and projection.
    style_loaded: bool,
    /// The draw calls of the last frame, and the bytes of the live textures
    /// and of the live buffers after it.
    stats: [f64; 3],
    /// The milliseconds that the frames since the last take spent
    /// rendering, then submitting.
    rendering: [f64; 2],
    /// The style's attributions and name, as `read_style_info` last read them.
    attributions: Vec<String>,
    style_name: String,
    /// Gesture-driven `CameraWillChange` events awaiting delivery to `Lab`.
    gesture_changes: Vec<CameraChange>,
    /// The next frame draws even when nothing changed.
    force: bool,
    /// Reference pair `(Instant::now(), now_ms)` from the latest `frame(now)`,
    /// used to map `Map::repaint_at()` onto `performance.now()`'s clock.
    clock_ref: Option<(Instant, f64)>,
    /// CSS pixels, and device pixels per CSS pixel.
    size: Size,
    pixel_ratio: f64,
    /// Keep wheel/pinch/tap zoom anchored at the camera's center (Follow mode).
    center_anchored_zoom: bool,
    /// The pointers that went down on the map and haven't lifted.
    pointers: Vec<u32>,
    /// Whether the most recent `pointer_down` was a primary click/touch (vs right-click).
    last_pointer_primary: bool,
    /// Whether a gesture reached a notch since `take_notch`.
    notched: bool,
    /// Whether a primary `SingleTap` occurred since `take_map_tap`.
    map_tapped: bool,
    /// Milliseconds of the pump's pool tasks since the last frame that drew.
    tasks: f64,
    /// What the frames up to the last one that drew spent on each phase
    /// (`frame_timings`).
    phases: [f64; PHASES],
    /// The terrain that the page adds to the style (`set_style_url`).
    terrain: Option<Terrain>,
    /// The projection type the page draws with, or `None` for the style's
    /// own (`set_projection`).
    projection: Option<String>,
    /// Shared Lab state machine for probes and global overlays.
    lab: Lab,
    /// The latest pointer position and the hits already shown on the page.
    hover: Option<ScreenCoordinate>,
    hover_moved: bool,
    inspection: Option<Inspection>,
    /// Pending host-side effects emitted by `lab` for `map-worker.ts`.
    lab_effects: Vec<WebLabHostEffect>,
    /// Last `frame(now)` timestamp for `Lab::tick`.
    last_lab_tick: Option<f64>,
    /// The key of the map's wake callback in `ON_WAKE`.
    wake_key: u64,
    /// The check of the GPU that `start_gpu_check` started.
    #[cfg(feature = "gpu-check")]
    gpu_check: GpuCheck,
}

#[wasm_bindgen]
impl WebMap {
    /// Creates an engine context and map at `width` x `height` CSS pixels, and
    /// attaches a surface target presenting to `canvas` (the page's canvas,
    /// transferred to this worker) with the build's backend: the browser's
    /// WebGPU, or WebGL2 in the `webgl` build. The tiles' workers run in the
    /// Web Workers that `mlnWebConfigureTileWorkers` set up.
    /// `load_shaper()` returns a promise of the shaper module
    /// (`web/pkg/mln_web_shaper.js`), initialized; the map calls it the first
    /// time a style declares font faces. `fallback_font_faces` is the JSON
    /// array of font files that every font stack falls back to, each an
    /// object with a `url` and an optional `unicode-range`, as in a font face
    /// of a style's `font-faces`. With `local_ideographs`, the map draws CJK
    /// glyphs with the browser's fonts rather than downloading them, as GL
    /// JS's `localIdeographFontFamily`.
    ///
    /// In the `webgl` build, the maps made on one canvas draw with its one
    /// WebGL2 context, each a whole frame at a time; callers can take the
    /// rendered frame from the canvas right after [`frame`](Self::frame)
    /// returns `true`. A browser gives a Web Worker only a few WebGL2
    /// contexts.
    ///
    /// Rejects with an error named `NotSupportedError` when the browser's
    /// API can't draw the map.
    #[expect(
        clippy::too_many_arguments,
        reason = "JavaScript passes the canvas, its size and ratio, and the map's options positionally"
    )]
    pub async fn create(
        canvas: web_sys::OffscreenCanvas,
        width: u32,
        height: u32,
        pixel_ratio: f64,
        load_shaper: js_sys::Function,
        fallback_font_faces: Option<String>,
        local_ideographs: bool,
        cap_drape_memory: Option<bool>,
        video_host: Option<VideoHost>,
    ) -> Result<WebMap, JsValue> {
        shaper::set_loader(load_shaper);
        let options = ContextOptions {
            fetch_preloads: PRELOADS.with(|preloads| preloads.borrow().clone()),
            ..ContextOptions::default()
        };
        let (registry, handles) = mln_example_common::registry_with_handles();
        let context = Context::with_registry(&options, registry).map_err(js_error)?;
        let wake_key = WAKE_KEYS.with(|keys| {
            keys.set(keys.get() + 1);
            keys.get()
        });

        let size = Size::new(width.max(1), height.max(1));
        let drape_memory_limit = cap_drape_memory.unwrap_or(false).then(|| {
            if size.width.max(size.height) <= 400 {
                16 << 20
            } else if size.width.min(size.height) <= 500 {
                96 << 20
            } else {
                192 << 20
            }
        });
        let options = MapOptions {
            video_players: video_host
                .map(|host| -> Arc<dyn mln_engine::video::VideoPlayers> { Arc::new(WebPlayers::new(host)) }),
            size,
            scale_factor: pixel_ratio,
            terrain: mln_engine::map::TerrainOptions { drape_memory_limit, ..Default::default() },
            fallback_font_faces,
            local_ideographs,
            ..Default::default()
        };
        let mut map = context.create_map(options).map_err(js_error)?;

        // Past the map's default of 60°, to look across terrain: 0° at orbital
        // zoom rising smoothly to 85° by street zoom.
        sent(map.set_camera_settings(&CameraSettingsOptions {
            max_pitch: Some(PitchLimit::default_with_max(MAX_PITCH)),
            ..Default::default()
        }));
        map.set_waker(Some(Arc::new(move || wake_host(wake_key))));

        let surface = Surface::web_canvas(canvas.into(), None).map_err(js_error)?;
        map.set_target_async(MapTarget::Surface { size, surface, device: None })
            .await
            .map_err(|error| not_supported(&error))?;

        let mut lab = Lab::new();
        lab.sync_camera_settings(&map.snapshot().camera_settings);

        Ok(WebMap {
            gestures: GestureRecognizer::new(map),
            _context: context,
            handles,
            loaded: false,
            style_loaded: false,
            stats: [0.0; 3],
            rendering: [0.0; 2],
            attributions: Vec::new(),
            style_name: String::new(),
            gesture_changes: Vec::new(),
            force: true,
            clock_ref: None,
            size,
            pixel_ratio,
            center_anchored_zoom: false,
            pointers: Vec::new(),
            last_pointer_primary: true,
            notched: false,
            map_tapped: false,
            tasks: 0.0,
            phases: [0.0; PHASES],
            terrain: None,
            projection: None,
            lab,
            hover: None,
            hover_moved: false,
            inspection: None,
            lab_effects: Vec::new(),
            last_lab_tick: None,
            wake_key,
            #[cfg(feature = "gpu-check")]
            gpu_check: GpuCheck::default(),
        })
    }

    /// Loads a style from a URL, and adds `terrain` to it once it loads:
    /// the JSON of web/styles.ts's `Terrain`, which a catalog entry of
    /// examples/styles.json can have. Fails when `terrain` isn't one.
    pub fn set_style_url(&mut self, url: &str, terrain: Option<String>) -> Result<(), JsValue> {
        let terrain = terrain.map(|json| Terrain::parse(&json)).transpose().map_err(js_error)?;
        self.terrain = terrain;
        self.loaded = false;
        self.gestures.camera_mut().set_style_url(url);
        Ok(())
    }

    /// Loads a style from a JSON string, and adds `terrain` to it once it
    /// loads, as [`set_style_url`](Self::set_style_url) does.
    pub fn set_style_json(&mut self, json: &str, terrain: Option<String>) -> Result<(), JsValue> {
        let terrain = terrain.map(|json| Terrain::parse(&json)).transpose().map_err(js_error)?;
        self.terrain = terrain;
        self.loaded = false;
        if let Err(error) = self.gestures.camera_mut().set_style_json(json) {
            tracing::error!(%error, "the map refused a style");
        }
        Ok(())
    }

    /// Draws the map with the style spec's projection type `projection`
    /// (`mercator`, `vertical-perspective` or `globe`) in place of the
    /// style's, now and in each style that loads after; `None` goes back to
    /// the style's own.
    pub fn set_projection(&mut self, projection: Option<String>) {
        self.projection = projection;
        if let Err(error) = set_projection(self.gestures.camera_mut(), self.projection.as_deref()) {
            log_refused(&error);
        }
    }

    /// Whether `set_projection` can draw the loaded style in another
    /// projection: its own projection puts its features on the Earth
    /// ([`style_projection_is_geographic`]).
    #[must_use]
    pub fn projection_overridable(&self) -> bool {
        style_projection_is_geographic(self.gestures.camera())
    }

    /// Moves the camera.
    pub fn jump_to(&mut self, latitude: f64, longitude: f64, zoom: f64, bearing: f64, pitch: f64) {
        let update = CameraUpdate {
            mode: CameraUpdateMode::Jump,
            camera: camera_options(latitude, longitude, zoom, bearing, pitch),
            animation: AnimationOptions::default(),
            phase: GesturePhase::None,
        };
        self.gestures.camera_mut().update_camera(&update);
    }

    /// The camera as `[latitude, longitude, zoom, bearing, pitch]`, in
    /// degrees but for the zoom.
    #[must_use]
    pub fn camera(&self) -> Vec<f64> {
        let cam = self.live_camera();
        vec![cam.latitude, cam.longitude, cam.zoom, cam.bearing, cam.pitch]
    }

    /// The full live camera as
    /// `[latitude, longitude, zoom, bearing, pitch, roll, fov]`.
    #[must_use]
    pub fn camera_full(&self) -> Vec<f64> {
        let cam = self.live_camera();
        vec![cam.latitude, cam.longitude, cam.zoom, cam.bearing, cam.pitch, cam.roll, cam.fov]
    }

    /// Where true geographic North points on screen at the camera's center,
    /// encoded as `[kind, value]`:
    /// - `[0, 0]` = unavailable (planar projection or out of domain),
    /// - `[1, angle_degrees]` = clockwise degrees from screen-up in `(-180, 180]`,
    /// - `[2, 0]` = at North Pole, `[2, 1]` = at South Pole.
    #[must_use]
    pub fn north_direction(&self) -> Vec<f64> {
        match self.gestures.camera().snapshot().north_direction {
            mln_engine::camera::NorthDirection::Unavailable => vec![0.0, 0.0],
            mln_engine::camera::NorthDirection::Angle(deg) => vec![1.0, deg],
            mln_engine::camera::NorthDirection::AtPole(mln_engine::camera::Pole::North) => vec![2.0, 0.0],
            mln_engine::camera::NorthDirection::AtPole(mln_engine::camera::Pole::South) => vec![2.0, 1.0],
        }
    }

    /// Eases the camera back to true North (or grid-up at a pole or on a
    /// planar projection) and resets pitch and roll to zero.
    pub fn reset_north(&mut self) {
        let converter = self.gestures.camera().view_converter();
        let target_bearing = converter.bearing_for_heading_at(&converter.camera().center, 0.0).unwrap_or(0.0);
        let update = CameraUpdate {
            mode: CameraUpdateMode::Ease,
            camera: CameraOptions {
                bearing: Some(target_bearing),
                pitch: Some(0.0),
                roll: Some(0.0),
                ..Default::default()
            },
            animation: AnimationOptions::new(Duration::from_millis(500)),
            phase: GesturePhase::None,
        };
        self.gestures.step_to(&update);
    }

    /// Sets the pitch limit preset (`"dynamic"`, `"fixed"`, or `"flat"`).
    pub fn set_pitch_limit(&mut self, preset: &str, animated: bool) {
        let Some(preset) = PitchLimitPreset::parse(preset) else {
            return;
        };
        let max_pitch = match preset {
            PitchLimitPreset::Dynamic => PitchLimit::default_with_max(MAX_PITCH),
            PitchLimitPreset::Fixed => PitchLimit::Fixed(MAX_PITCH),
            PitchLimitPreset::Flat => PitchLimit::Fixed(0.0),
        };
        sent(self.gestures.camera_mut().set_camera_settings(&CameraSettingsOptions {
            max_pitch: Some(max_pitch),
            animation: animated.then(|| AnimationOptions::new(Duration::from_millis(400))),
            ..Default::default()
        }));
        self.lab.sync_camera_settings(&self.gestures.camera().snapshot().camera_settings);
    }

    /// Sets the bearing limit preset (`"auto"`, `"free"`, or `"locked"`).
    pub fn set_bearing_limit(&mut self, preset: &str, animated: bool) {
        let Some(preset) = BearingLimitPreset::parse(preset) else {
            return;
        };
        let bearing = match preset {
            BearingLimitPreset::Auto => BearingLimit::DEFAULT,
            BearingLimitPreset::Free => BearingLimit::Free,
            BearingLimitPreset::Locked => BearingLimit::Locked { bearing: 0.0 },
        };
        sent(self.gestures.camera_mut().set_camera_settings(&CameraSettingsOptions {
            bearing: Some(bearing),
            animation: animated.then(|| AnimationOptions::new(Duration::from_millis(400))),
            ..Default::default()
        }));
        self.lab.sync_camera_settings(&self.gestures.camera().snapshot().camera_settings);
    }

    /// Enables or disables interactive elastic rubber-band camera limits.
    pub fn set_elastic_limits(&mut self, enabled: bool) {
        let elasticity = if enabled {
            mln_engine::camera::CameraElasticity::DEFAULT
        } else {
            mln_engine::camera::CameraElasticity::NONE
        };
        sent(
            self.gestures
                .camera_mut()
                .set_camera_settings(&CameraSettingsOptions { elasticity: Some(elasticity), ..Default::default() }),
        );
        self.lab.sync_camera_settings(&self.gestures.camera().snapshot().camera_settings);
    }

    /// Lets drags and zooms on the globe turn the bearing with the planet,
    /// so that a drag carries on over a pole (`GlobePanMode::Trackball` with
    /// unconstrained bearing). Off, as the map starts, they use turntable mode
    /// with the default north-up-at-low-zoom bearing limit.
    pub fn set_globe_free_bearing(&mut self, free_bearing: bool) {
        let options = CameraSettingsOptions {
            globe_pan_mode: Some(if free_bearing { GlobePanMode::Trackball } else { GlobePanMode::Turntable }),
            bearing: Some(if free_bearing { BearingLimit::Free } else { BearingLimit::DEFAULT }),
            ..Default::default()
        };
        sent(self.gestures.camera_mut().set_camera_settings(&options));
        self.lab.sync_camera_settings(&self.gestures.camera().snapshot().camera_settings);
    }

    /// Jumps to another map's camera, for a comparison that this map
    /// follows: its own motion stops (an ease, momentum, a wheel's eased
    /// zoom).
    pub fn follow(&mut self, latitude: f64, longitude: f64, zoom: f64, bearing: f64, pitch: f64) {
        self.gestures.camera_mut().cancel_transitions();
        let update = CameraUpdate {
            mode: CameraUpdateMode::Jump,
            camera: camera_options(latitude, longitude, zoom, bearing, pitch),
            animation: AnimationOptions::default(),
            phase: GesturePhase::None,
        };
        self.gestures.step_to(&update);
    }

    /// Reads the style's attributions and name for `attributions` and
    /// `style_name`.
    pub fn read_style_info(&mut self) {
        let core = self.gestures.camera();
        let style = core.style();
        let attributions = style
            .sources()
            .iter()
            .filter_map(|source| core.registry().source_attribution(source).filter(|a| !a.is_empty()))
            .collect::<Vec<_>>();
        let name = style.name().to_owned();
        self.attributions = attributions;
        self.style_name = name;
    }

    /// The attributions of the style's sources that have one, as HTML, as
    /// `read_style_info` last read them. A source that links a TileJSON has
    /// one once the TileJSON loads.
    #[must_use]
    pub fn attributions(&self) -> Vec<String> {
        self.attributions.clone()
    }

    /// The style's `name`, or an empty string, as `read_style_info` last
    /// read it.
    #[must_use]
    pub fn style_name(&self) -> String {
        self.style_name.clone()
    }

    /// The canvas's width and height in device pixels: the map's size at
    /// [`scale_factor`](Self::scale_factor).
    pub fn canvas_size(&self) -> Result<Vec<u32>, JsValue> {
        let extent = LogicalExtent { size: self.size, scale_factor: self.gestures.camera().scale_factor() };
        let size = extent.physical_size().ok_or_else(|| JsValue::from_str("the map's size has no device pixels"))?;
        Ok(vec![size.width, size.height])
    }

    /// Device pixels per CSS pixel that the map draws at.
    #[must_use]
    pub fn scale_factor(&self) -> f64 {
        self.gestures.camera().scale_factor()
    }

    /// Resizes the map and the canvas to `width` x `height` CSS pixels.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), JsValue> {
        self.size = Size::new(width.max(1), height.max(1));
        self.resize_target()
    }

    /// Draws the map at `pixel_ratio` device pixels per CSS pixel from now
    /// on, as on a display of another density, keeping its tiles, and sizes
    /// the canvas for it.
    pub fn set_pixel_ratio(&mut self, pixel_ratio: f64) -> Result<(), JsValue> {
        self.pixel_ratio = pixel_ratio;
        self.resize_target()
    }

    /// One animation frame at `now` (milliseconds, the clock of the input
    /// methods' `time`): drains map events, ticks the gesture recognizer and
    /// active Lab probe, and renders a frame if the map has something new to
    /// draw. Returns whether a frame was rendered, leaving the canvas holding
    /// the rendered frame for the caller to read or copy in this turn. Fails
    /// when the render target fails, with an error named `DeviceLostError`
    /// when it lost its device, as a browser's WebGPU target does when its GPU
    /// process restarts.
    pub fn frame(&mut self, now: f64) -> Result<bool, JsValue> {
        self.clock_ref = Some((Instant::now(), now));
        // The pool tasks that the pump ran since the last frame: with no
        // tile workers, the tiles' parsing and layout among them.
        self.tasks += pump::take_pool_time().as_secs_f64() * 1000.0;
        self.process_map_events();
        // Ticked in each animation frame, which the page asks for by
        // `next_frame`, the recognizer's deadlines among the rest.
        self.gestures.tick(now);
        self.answer_events();
        self.process_map_events();

        let gesture_changes = std::mem::take(&mut self.gesture_changes);
        for change in gesture_changes {
            let effects = self.lab.on_camera_change(change, self.gestures.camera_mut());
            self.run_lab_effects(effects);
        }
        let live_cam = self.live_camera();
        self.lab.set_live_camera(live_cam);
        self.lab.sync_lod(self.gestures.camera_mut());
        if self.lab.needs_tick() {
            if let Some(prev) = self.last_lab_tick {
                let dt_ms = (now - prev).clamp(0.0, 100.0);
                if dt_ms > 0.0 {
                    let effects = self.lab.tick(dt_ms, self.gestures.camera_mut());
                    self.run_lab_effects(effects);
                }
            }
            self.last_lab_tick = Some(now);
        } else {
            self.last_lab_tick = None;
        }
        if std::mem::take(&mut self.style_loaded) {
            self.customize_style();
        }

        let force = std::mem::take(&mut self.force);
        let mut drew = false;
        if force || self.gestures.camera().has_pending_update() {
            let mode = if force { DemandMode::Force } else { DemandMode::IfChanged };
            let result = self.gestures.camera_mut().render(mode).map_err(render_error)?;
            self.process_map_events();
            match result.disposition {
                FrameDisposition::Rendered => drew = true,
                FrameDisposition::Failed => {
                    return Err(js_error(Error::failed("the render target failed")));
                }
                FrameDisposition::TargetNotReady => {
                    self.force |= force;
                }
                FrameDisposition::NoUpdate | FrameDisposition::Superseded => {}
            }
        }
        if drew {
            let [rendering, submitting] = std::mem::take(&mut self.rendering);
            self.phases = [rendering, submitting, std::mem::take(&mut self.tasks)];
        }
        self.inspect_hover(drew);
        Ok(drew)
    }

    /// When the page should next run [`frame`](Self::frame): `0` for its
    /// next animation frame, a time on `frame`'s clock for the next scheduled
    /// repaint or gesture tick, or undefined while the map waits only for what
    /// [`set_wake`](Self::set_wake)'s `wake` announces.
    #[must_use]
    pub fn next_frame(&self) -> Option<f64> {
        let due = self.style_loaded
            || !self.gesture_changes.is_empty()
            || self.force
            || self.gestures.camera().has_pending_update()
            || self.lab.needs_tick();
        if due {
            return Some(0.0);
        }
        let repaint = self.gestures.camera().repaint_at().map(|at| {
            let now = Instant::now();
            if at <= now {
                0.0
            } else if let Some((ref_instant, ref_now)) = self.clock_ref {
                ref_now + at.saturating_duration_since(ref_instant).as_secs_f64() * 1000.0
            } else {
                0.0
            }
        });
        let gesture = self.gestures.next_tick().map(|tick| match tick {
            NextTick::Frame => 0.0,
            NextTick::At(time) => time,
        });
        match (repaint, gesture) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// Calls `wake()` when the map has new work for [`frame`](Self::frame)
    /// that [`next_frame`](Self::next_frame) didn't foresee: finished fetches,
    /// tile worker replies, or glyph loads. It runs on this thread, possibly
    /// inside a call into the map, so it must not call into the map itself,
    /// only ask for an animation frame.
    pub fn set_wake(&self, wake: js_sys::Function) {
        ON_WAKE.with(|wakes| wakes.borrow_mut().insert(self.wake_key, wake));
    }

    /// The milliseconds of work on this thread since the frame that drew
    /// before the last one that drew, up to its end, by phase: the
    /// renderer's frames (updating the sources and layers, placing symbols,
    /// uploading and encoding), their submission, and the pump's pool
    /// tasks (with no tile workers, the tiles' parsing and layout).
    #[must_use]
    pub fn frame_timings(&self) -> Vec<f64> {
        self.phases.to_vec()
    }

    /// The graphics context's counters: the draw calls of the last frame it
    /// drew, and the bytes of its live textures and of its live buffers.
    #[must_use]
    pub fn render_stats(&self) -> Vec<f64> {
        self.stats.to_vec()
    }

    /// A pointer went down on the canvas, at `x`, `y` CSS pixels from its
    /// top-left corner: `kind` is the DOM `pointerType` ("mouse", "touch" or
    /// "pen"), `button` the DOM `button` (0 primary, 1 middle, 2 secondary)
    /// and `modifiers` the bits of [`SHIFT`] and [`CTRL`]. `time` is in milliseconds
    /// on the clock `frame` gets. Returns whether the map used it.
    #[expect(clippy::too_many_arguments, reason = "JavaScript passes the DOM pointer event's fields positionally")]
    pub fn pointer_down(
        &mut self,
        id: u32,
        kind: &str,
        button: i32,
        x: f64,
        y: f64,
        modifiers: u32,
        time: f64,
    ) -> bool {
        self.pointer_leave();
        let kind = match kind {
            "touch" => PointerKind::Touch,
            "pen" => PointerKind::Pen,
            _ => PointerKind::Mouse,
        };
        // The secondary button rotates and tilts; the middle one means
        // nothing to the map.
        let drag_action = match button {
            0 => DragAction::Pan,
            2 => DragAction::Rotate,
            _ => return false,
        };
        self.last_pointer_primary = button == 0;
        self.gesture(Input::Modes(key_modes(modifiers)), time);
        self.pointers.push(id);
        self.gesture(
            Input::PointerDown {
                id,
                kind,
                position: ScreenCoordinate::new(x, y),
                drag_action,
                flags: PointerFlags::for_kind(kind),
            },
            time,
        )
    }

    /// A pointer moved (see `pointer_down`).
    pub fn pointer_move(&mut self, id: u32, x: f64, y: f64, time: f64, hovering: bool) -> bool {
        let position = ScreenCoordinate::new(x, y);
        if hovering && self.pointers.is_empty() && self.lab.can_hover() {
            self.hover_moved |= self.hover != Some(position);
            self.hover = Some(position);
        } else {
            self.pointer_leave();
        }
        self.gesture(Input::PointerMove { id, position }, time)
    }

    /// Ends a transient inspection without dismissing a tap or a showcase.
    pub fn pointer_leave(&mut self) {
        self.hover = None;
    }

    /// A pointer went up (see `pointer_down`).
    pub fn pointer_up(&mut self, id: u32, x: f64, y: f64, time: f64) -> bool {
        self.pointers.retain(|&p| p != id);
        self.gesture(Input::PointerUp { id, position: ScreenCoordinate::new(x, y) }, time)
    }

    /// The browser took a pointer away (`pointercancel`).
    pub fn pointer_cancel(&mut self, id: u32, time: f64) -> bool {
        self.pointers.retain(|&p| p != id);
        self.pointer_leave();
        self.gesture(Input::PointerCancel { id }, time)
    }

    /// A DOM `wheel` event, as the page classifies it (web/main.ts): at
    /// (`x`, `y`), `amount` detents of a mouse wheel when `kind` is
    /// [`WHEEL_NOTCHES`], a third of a level each and eased, or `amount`
    /// pixels of continuous scrolling when it is [`WHEEL_PIXELS`], 1/300
    /// level each; positive scrolls down, zooming out. With Ctrl, which
    /// browsers add to a trackpad pinch, pixels zoom 1/100 level each.
    pub fn wheel(&mut self, x: f64, y: f64, kind: u32, amount: f64, modifiers: u32, time: f64) -> bool {
        debug_assert!(kind == WHEEL_NOTCHES || kind == WHEEL_PIXELS, "wheel kind {kind}");
        let (discrete, mut zoom) = match kind {
            WHEEL_NOTCHES => (true, -amount / 3.0),
            _ if modifiers & CTRL != 0 => (false, -amount / 100.0),
            _ => (false, -amount / 300.0),
        };
        // Continuous scroll (trackpad two-finger scroll) receives OS momentum
        // without a finger-lift event; clamp it to resting zoom limits so it
        // does not stick in elastic overscroll. Trackpad pinch (`CTRL`) and
        // touch pinch stay elastic.
        if kind == WHEEL_PIXELS && modifiers & CTRL == 0 {
            let (min, max) = self.gestures.camera().zoom_headroom();
            zoom = zoom.clamp(min.min(0.0), max.max(0.0));
            if zoom == 0.0 {
                return true;
            }
        }
        let anchor = Some(ScreenCoordinate::new(x, y));
        let pan = ScreenCoordinate::default();
        self.gesture(Input::Delta { anchor, discrete, pan, zoom, bearing: 0.0, pitch: 0.0 }, time)
    }

    /// A DOM `keydown`, by its `key`, each repeating while held: the arrows
    /// pan 100 px (Shift: turn 15° and tilt 10°), `+`/`=` and `-`/`_` zoom a
    /// level (Shift: two), and Escape drops a drag; the map ignores the
    /// others and returns false. Repeats move half as far as the initial press.
    pub fn key(&mut self, key: &str, modifiers: u32, repeat: bool, time: f64) -> bool {
        self.gesture(Input::Modes(key_modes(modifiers)), time);
        let shift = modifiers & SHIFT != 0;
        let levels = if shift { 2.0 } else { 1.0 };
        let (pan, zoom, bearing, pitch) = match (key, shift) {
            ("Escape", _) => return self.cancel_pointers(time),
            ("+" | "=", _) => ((0.0, 0.0), levels, 0.0, 0.0),
            ("-" | "_", _) => ((0.0, 0.0), -levels, 0.0, 0.0),
            ("ArrowLeft", true) => ((0.0, 0.0), 0.0, -15.0, 0.0),
            ("ArrowRight", true) => ((0.0, 0.0), 0.0, 15.0, 0.0),
            ("ArrowUp", true) => ((0.0, 0.0), 0.0, 0.0, 10.0),
            ("ArrowDown", true) => ((0.0, 0.0), 0.0, 0.0, -10.0),
            ("ArrowLeft", false) => ((100.0, 0.0), 0.0, 0.0, 0.0),
            ("ArrowRight", false) => ((-100.0, 0.0), 0.0, 0.0, 0.0),
            ("ArrowUp", false) => ((0.0, 100.0), 0.0, 0.0, 0.0),
            ("ArrowDown", false) => ((0.0, -100.0), 0.0, 0.0, 0.0),
            _ => return false,
        };
        let factor = if repeat { 0.5 } else { 1.0 };
        let pan = ScreenCoordinate::new(pan.0 * factor, pan.1 * factor);
        self.gesture(
            Input::Delta {
                anchor: None,
                discrete: true,
                pan,
                zoom: zoom * factor,
                bearing: bearing * factor,
                pitch: pitch * factor,
            },
            time,
        )
    }

    /// A modifier key went down or up: `modifiers` are the bits held now.
    pub fn modifiers(&mut self, modifiers: u32, time: f64) -> bool {
        self.gesture(Input::Modes(key_modes(modifiers)), time)
    }

    /// Whether a gesture reached a notch since the last call, for the page
    /// to play a haptic.
    pub fn take_notch(&mut self) -> bool {
        std::mem::take(&mut self.notched)
    }

    /// Whether a normal primary click (`GestureEvent::SingleTap`) occurred on
    /// the map since the last call, for dismissing transient popovers without
    /// firing on pans or right-click drags.
    pub fn take_map_tap(&mut self) -> bool {
        std::mem::take(&mut self.map_tapped)
    }

    /// Whether the active style document has parsed and no newer
    /// [`set_style_url`](Self::set_style_url) call has started since.
    #[must_use]
    pub fn style_document_loaded(&self) -> bool {
        self.gestures.camera().style_document_loaded()
    }

    /// The canvas lost focus: its pointers and keys end here.
    pub fn blur(&mut self, time: f64) -> bool {
        self.pointer_leave();
        self.gesture(Input::Modes(Modes::default()), time);
        self.cancel_pointers(time)
    }

    /// The box a box-zoom drag zooms to while it is drawn, as `[x0, y0, x1,
    /// y1]` in CSS pixels, for the page to show; otherwise undefined.
    #[must_use]
    pub fn box_zoom(&self) -> Option<Vec<f64>> {
        self.gestures.box_zoom().map(|[a, b]| vec![a.x, a.y, b.x, b.y])
    }

    /// Whether the style loaded and every tile and resource the map needs is
    /// loaded and drawn.
    #[must_use]
    pub fn is_fully_loaded(&mut self) -> bool {
        self.process_map_events();
        self.loaded && self.gestures.camera().snapshot().fully_loaded
    }

    /// Draws a frame with the next animation frame, even if nothing changed,
    /// for the page to read from the canvas right after [`frame`](Self::frame).
    pub fn request_pixels(&mut self) {
        self.force = true;
    }

    /// Monotonically increasing revision of the Lab UI snapshot.
    #[must_use]
    pub fn lab_revision(&self) -> u64 {
        self.lab.revision()
    }

    /// Current Lab UI snapshot as JSON.
    #[must_use]
    pub fn lab_snapshot_json(&self) -> String {
        serde_json::to_string(&self.lab.snapshot()).unwrap_or_else(|_| "{}".to_owned())
    }

    /// Activates the probe with `id`, or exits the active probe for `None`.
    pub fn lab_select_probe(&mut self, id: Option<String>) {
        let effects = self.lab.select_probe(id.as_deref(), self.gestures.camera_mut());
        drop(id);
        self.run_lab_effects(effects);
    }

    /// Stops a style-owning probe because the host is loading another style,
    /// optionally deferring `next_camera` (`[lat, lon, zoom, bearing, pitch]`)
    /// until that replacement style finishes loading.
    pub fn lab_dismiss_style_probe(&mut self, next_camera: Option<Vec<f64>>) {
        let deferred = next_camera.and_then(|c| {
            let [lat, lon, zoom, bearing, pitch] = c.try_into().ok()?;
            Some(CameraUpdate {
                mode: CameraUpdateMode::Jump,
                camera: camera_options(lat, lon, zoom, bearing, pitch),
                animation: AnimationOptions::default(),
                phase: GesturePhase::None,
            })
        });
        let effects = self.lab.dismiss_style_probe(self.gestures.camera_mut(), deferred);
        self.run_lab_effects(effects);
    }

    /// Applies one control change (JSON-encoded `ControlValue`) to the active probe.
    pub fn lab_set_control(&mut self, id: &str, value_json: &str) {
        if let Ok(value) = serde_json::from_str::<ControlValue>(value_json) {
            let effects = self.lab.set_control(id, value, self.gestures.camera_mut());
            self.run_lab_effects(effects);
        }
    }

    /// Applies one change (JSON-encoded `ControlValue`) to a control of the Camera popover.
    pub fn lab_set_camera_control(&mut self, id: &str, value_json: &str) {
        if let Ok(value) = serde_json::from_str::<ControlValue>(value_json) {
            let effects = self.lab.set_camera_control(id, value, self.gestures.camera_mut());
            self.run_lab_effects(effects);
        }
    }

    /// Applies one change (JSON-encoded `ControlValue`) to a control of the Level of detail popover.
    pub fn lab_set_lod_control(&mut self, id: &str, value_json: &str) {
        if let Ok(value) = serde_json::from_str::<ControlValue>(value_json) {
            let effects = self.lab.set_lod_control(id, &value, self.gestures.camera_mut());
            self.run_lab_effects(effects);
        }
    }

    /// Toggles one of the developer tools (`label-boxes`, `inspect`).
    pub fn lab_set_tool(&mut self, id: &str, on: bool) {
        let effects = self.lab.set_tool(id, on, self.gestures.camera_mut());
        self.run_lab_effects(effects);
    }

    /// Dismisses the anchored map popup.
    pub fn lab_clear_popup(&mut self) {
        self.pointer_leave();
        self.lab.clear_popup();
    }

    /// Returns whether the active probe owns the style document.
    #[must_use]
    pub fn lab_active_owns_style(&self) -> bool {
        self.lab.active_owns_style()
    }

    /// Drains queued host-level Lab effects as a JSON array, if any.
    pub fn lab_take_host_effects_json(&mut self) -> Option<String> {
        if self.lab_effects.is_empty() {
            return None;
        }
        let effects = std::mem::take(&mut self.lab_effects);
        serde_json::to_string(&effects).ok()
    }

    /// Called by `map-worker.ts` once every tile worker has acknowledged an
    /// `OpeningHoursClock` update, so relayout jobs see the new timestamp.
    pub fn lab_clock_synced(&mut self) {
        self.gestures.camera_mut().invalidate_expression_functions(Some(&[IS_OPEN_NOW_EXPRESSION]));
    }

    /// Installs opaque RGBA pixels only while their showcase is still active.
    pub fn lab_style_image(&mut self, probe: &str, id: String, width: u32, height: u32, rgba: Vec<u8>) {
        if self.lab.active_probe_id() != Some(probe)
            || width.checked_mul(height).and_then(|n| n.checked_mul(4)) != Some(rgba.len() as u32)
        {
            return;
        }
        let bitmap = PremultipliedImage::from_vec(Size::new(width, height), rgba);
        let result =
            StyleImage::new(id, bitmap, 1.0, false, Vec::new(), Vec::new(), None, None, None).and_then(|mut image| {
                image.keep_unused = true;
                self.gestures.camera_mut().set_style_image(image)
            });
        if let Err(error) = result {
            log_refused(&error);
        }
    }

    /// Delivers the result of a `WebLabHostEffect::FetchJson` back into the Lab.
    pub fn lab_fetch_result(&mut self, request_id: f64, ok: bool, payload: String) {
        let result = if ok { Ok(payload) } else { Err(payload) };
        let effects = self.lab.on_fetch_result(request_id as u64, result, self.gestures.camera_mut());
        self.run_lab_effects(effects);
    }
}

#[cfg(feature = "gpu-check")]
#[wasm_bindgen]
impl WebMap {
    /// Starts `mln_builtins`' conformance cases of writes from JS arrays, and
    /// of writes while the instance's memory grows, on a `Gpu` of the map's
    /// backend made for the check, whose frames `take_gpu_check` checks.
    /// Only check/check.mjs asks for it.
    pub fn start_gpu_check(&self) {
        self.gpu_check.start();
    }

    /// Whether the GPU has the frames of the check that `start_gpu_check`
    /// started, which passed their checks. Fails when the check couldn't
    /// run, and panics where one of a frame's checks doesn't hold.
    pub fn take_gpu_check(&self) -> Result<bool, JsValue> {
        self.gpu_check.take().map_err(js_error)
    }
}

impl Drop for WebMap {
    fn drop(&mut self) {
        // A thread that is ending has dropped the maps' wakes already.
        let _ = ON_WAKE.try_with(|wakes| wakes.borrow_mut().remove(&self.wake_key));
    }
}

/// `WebMap::wheel`'s `kind`, as web/protocol.ts's `WHEEL_PIXELS` and
/// `WHEEL_NOTCHES` send it.
const WHEEL_PIXELS: u32 = 0;
const WHEEL_NOTCHES: u32 = 1;

/// The input methods' `modifiers` bits: Shift 1, Ctrl 2, Alt 4, Meta 8.
const SHIFT: u32 = 1;
const CTRL: u32 = 2;

/// What held keys do: Ctrl rotates and tilts on a drag, and Shift zooms to a
/// box on a drag and out on a double click.
fn key_modes(modifiers: u32) -> Modes {
    let shift = modifiers & SHIFT != 0;
    Modes { rotate: modifiers & CTRL != 0, box_zoom: shift, zoom_out: shift }
}

fn camera_options(latitude: f64, longitude: f64, zoom: f64, bearing: f64, pitch: f64) -> CameraOptions {
    CameraOptions {
        center: LatLng::new(latitude, longitude).ok(),
        zoom: Some(zoom),
        bearing: Some(bearing),
        pitch: Some(pitch),
        ..Default::default()
    }
}

/// Calls the `wake` that `WebMap::set_wake` gave the map with this
/// `wake_key`, if any. Off this thread, or while the wakes change, it
/// does nothing.
fn wake_host(key: u64) {
    let wake = ON_WAKE.try_with(|wakes| wakes.try_borrow().ok()?.get(&key).cloned()).ok().flatten();
    if let Some(wake) = wake {
        let _ = wake.call0(&JsValue::NULL);
    }
}

/// Logs an error when the map refuses a command, returning `None`.
fn sent<T>(result: Result<T, Error>) -> Option<T> {
    result.map_err(|error| log_refused(&error)).ok()
}

fn log_refused(error: &Error) {
    tracing::error!(%error, "the map refused a command");
}

/// An error named `name`, which web/map-worker.ts tells apart from the
/// others by its name.
fn named_error(name: &str, message: &impl std::fmt::Display) -> JsValue {
    let error = js_sys::Error::new(&message.to_string());
    error.set_name(name);
    error.into()
}

/// The browser's API can't draw the map, because of `reason`.
fn not_supported(reason: &impl std::fmt::Display) -> JsValue {
    named_error("NotSupportedError", &format!("the map can't draw: {reason}"))
}

fn render_error(error: Error) -> JsValue {
    match error.kind {
        ErrorKind::TargetLost => named_error("DeviceLostError", &error),
        _ => js_error(error),
    }
}

/// How far the page lets the camera tilt, in degrees; compare.ts's GL JS
/// map tilts as far.
const MAX_PITCH: f64 = 85.0;

impl WebMap {
    fn process_map_events(&mut self) {
        let events = self.gestures.camera_mut().drain_events();
        let _ = self.gestures.camera_mut().drain_command_ends();
        for event in events {
            match event {
                MapEvent::LoadingFinished => self.loaded = true,
                MapEvent::CameraNotch(_) => self.notched = true,
                MapEvent::StyleLoaded => self.style_loaded = true,
                MapEvent::CameraWillChange(change) if change.source == CameraChangeSource::Gesture => {
                    self.gesture_changes.push(change);
                }
                MapEvent::LoadingFailed(error) => {
                    web_sys::console::error_1(&JsValue::from_str(&format!("map failed to load: {error:?}")));
                }
                MapEvent::RenderFrameFinished(status) => {
                    let stats = &status.rendering_stats;
                    self.stats = [f64::from(stats.num_draw_calls), stats.mem_textures as f64, stats.mem_buffers as f64];
                    self.rendering[0] += stats.encoding_time * 1000.0;
                    self.rendering[1] += stats.rendering_time * 1000.0;
                }
                _ => {}
            }
        }
    }

    /// Adds the page's terrain to the style that loaded, draws it with the
    /// page's projection, and re-applies any active Lab probe & global overlays.
    fn customize_style(&mut self) {
        let terrain = if self.lab.active_owns_style() { None } else { self.terrain.clone() };
        let projection = self.projection.clone();
        if terrain.is_some() || projection.is_some() {
            let core = self.gestures.camera_mut();
            let edited = terrain.as_ref().map_or(Ok(()), |terrain| add_terrain(core, terrain));
            let edited = edited.and_then(|()| match &projection {
                Some(projection) => set_projection(core, Some(projection)),
                None => Ok(()),
            });
            if let Err(error) = edited {
                log_refused(&error);
            }
        }
        let effects = self.lab.on_style_loaded(self.gestures.camera_mut());
        self.run_lab_effects(effects);
    }

    fn live_camera(&self) -> LiveCamera {
        LiveCamera::from_camera(&CameraOptions::from(self.gestures.camera().camera()))
    }

    fn run_lab_effects(&mut self, effects: Vec<LabEffect>) {
        let mut queue = VecDeque::from(effects);
        while let Some(effect) = queue.pop_front() {
            match effect {
                LabEffect::LoadStyleJson { json, dark } => {
                    self.terrain = None;
                    self.loaded = false;
                    if let Err(error) = self.gestures.camera_mut().set_style_json(&json) {
                        tracing::error!(%error, "the map refused a showcase style");
                    }
                    self.lab_effects.push(WebLabHostEffect::ProbeStyleDark { dark });
                }
                LabEffect::LoadCatalogStyle(key) => {
                    self.lab_effects.push(WebLabHostEffect::LoadCatalogStyle { key: key.to_owned() });
                }
                LabEffect::RestoreCatalogStyle => {
                    self.lab_effects.push(WebLabHostEffect::RestoreCatalogStyle);
                }
                LabEffect::Camera(update) => {
                    self.gestures.camera_mut().update_camera(&update);
                }
                LabEffect::FitBounds { bounds, margin, mode, duration_ms } => {
                    let update = mln_example_common::lab::fit_bounds_update(margin, mode, duration_ms);
                    sent(self.gestures.camera_mut().fit_camera(&CameraFitArea::Bounds(bounds), &update));
                }
                LabEffect::SetProjection(spec) => {
                    self.set_projection(spec.clone());
                    self.lab_effects.push(WebLabHostEffect::Projection { projection: spec });
                }
                LabEffect::SetGlobeTrackball(trackball) => {
                    self.lab_effects.push(WebLabHostEffect::FreeBearing { on: trackball });
                }
                LabEffect::SetCenterAnchoredZoom(on) => {
                    self.center_anchored_zoom = on;
                    let mut options = self.gestures.options().clone();
                    apply_follow_anchors(&mut options, on);
                    let _ = self.gestures.set_options(options);
                }
                LabEffect::SyncOpeningHoursClock(unix_seconds) => {
                    self.handles.set_opening_hours_unix_seconds(unix_seconds);
                    self.lab_effects.push(WebLabHostEffect::SyncClock { unix_seconds: unix_seconds as f64 });
                }
                LabEffect::QueryRenderedFeatures { screen, layers } => {
                    let options = RenderedQueryOptions::new(layers, None);
                    if let Some(features) = sent(
                        self.gestures
                            .camera_mut()
                            .query_rendered_features(&RenderedQueryGeometry::Point(screen), &options),
                    ) {
                        let hits: Vec<QueryHit> = features.iter().map(QueryHit::from_feature).collect();
                        queue.extend(self.lab.on_query_result(screen, &hits, self.gestures.camera_mut()));
                    }
                }
                LabEffect::LoadStyleImage { id, file } => {
                    if let Some(probe) = self.lab.active_probe_id() {
                        self.lab_effects.push(WebLabHostEffect::LoadStyleImage { probe, id, file });
                    }
                }
                LabEffect::FetchJson { request_id, url } => {
                    self.lab_effects.push(WebLabHostEffect::FetchJson { request_id, url });
                }
            }
        }
    }

    // A stationary pointer can acquire a new feature as the map moves or a
    // tile arrives. Idle frames and intermediate pointer samples need no query.
    fn inspect_hover(&mut self, drew: bool) {
        let moved = std::mem::take(&mut self.hover_moved);
        if !self.lab.can_hover() {
            self.hover = None;
        }
        let Some(screen) = self.hover else {
            if self.inspection.take().is_some() {
                self.lab_effects.push(WebLabHostEffect::Hover { popup: None });
            }
            return;
        };
        if !moved && !drew {
            return;
        }
        let inspection = sent(
            self.gestures
                .camera_mut()
                .query_rendered_features(&RenderedQueryGeometry::Point(screen), &RenderedQueryOptions::new(None, None)),
        )
        .and_then(|features| Inspection::from_features(&features));
        if inspection != self.inspection {
            let popup = inspection.as_ref().map(|hit| hit.popup(screen));
            self.lab_effects.push(WebLabHostEffect::Hover { popup });
            self.inspection = inspection;
        }
    }

    /// Feeds one input to the gesture recognizer, and answers its events.
    /// Returns whether the map used the input.
    fn gesture(&mut self, mut input: Input, time: f64) -> bool {
        if self.center_anchored_zoom
            && let Input::Delta { anchor, .. } = &mut input
        {
            *anchor = None;
        }
        let used = self.gestures.handle(input, time);
        self.answer_events();
        used
    }

    /// Primary single taps dismiss transient popovers and go to the Lab.
    fn answer_events(&mut self) {
        let mut taps = Vec::new();
        for event in self.gestures.take_events() {
            match event {
                GestureEvent::SingleTap { position, .. } if self.last_pointer_primary => {
                    self.map_tapped = true;
                    taps.push(position);
                }
                _ => {}
            }
        }
        for screen in taps {
            let lng_lat = self.gestures.camera().view_converter().lat_lng_for_pixel(&screen, WrapMode::Unwrapped).ok();
            let effects = self.lab.on_tap(TapEvent { screen, lng_lat }, self.gestures.camera_mut());
            self.run_lab_effects(effects);
        }
    }

    /// Cancels every pointer down on the map; returns whether there was one.
    fn cancel_pointers(&mut self, time: f64) -> bool {
        let pointers = std::mem::take(&mut self.pointers);
        for &id in &pointers {
            self.gesture(Input::PointerCancel { id }, time);
        }
        !pointers.is_empty()
    }

    /// Sizes the map and canvas to the map's size and pixel ratio.
    fn resize_target(&mut self) -> Result<(), JsValue> {
        let extent = LogicalExtent { size: self.size, scale_factor: self.pixel_ratio };
        self.gestures.camera_mut().resize(extent).map_err(js_error)
    }
}
