//! Shared harness for `mln-rs` integration tests directly over `mln_engine::Map`
//! and `mln_builtins`.

pub(crate) mod display;
pub(crate) mod mvt;

use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::{Arc, Once};
use std::time::Duration;

use mln_rs::mln_engine::RenderMode;
use mln_rs::mln_engine::camera::CameraOptions;
use mln_rs::mln_engine::geo::ScreenCoordinate;
use mln_rs::mln_engine::map::{MapEvent, MapMode, RenderFrameStatus};
use mln_rs::mln_engine::storage::{Kind, Resource, Response};
use mln_rs::mln_engine::tile::feature::Feature;
use mln_rs::mln_style::bitmap::PremultipliedImage;
use mln_rs::mln_style::size::Size;
use mln_rs::mln_style::time::Instant;
use mln_rs::{
    Context, ContextOptions, DemandMode, Device, Error, FrameDisposition, FrameResult, Map, MapOptions, MapTarget,
    RenderedQueryGeometry, RenderedQueryOptions, ResourceRequest, SourceQueryOptions,
};
use parking_lot::{Condvar, Mutex};

pub(crate) const EMPTY_STYLE: &str = r#"{"version":8,"sources":{},"layers":[]}"#;

// MARK: - Fixtures

/// `testdata/`, the fixtures that these tests read, such as
/// "test/fixtures/api/empty.json".
pub(crate) fn fixtures_root() -> PathBuf {
    PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR")).join("testdata")
}

/// The bytes of the fixture at `path`, relative to [`fixtures_root`].
pub(crate) fn read_bytes(path: &str) -> Vec<u8> {
    let full = fixtures_root().join(path);
    std::fs::read(&full).unwrap_or_else(|e| panic!("{}: {e}", full.display()))
}

pub(crate) fn read_file(path: &str) -> String {
    String::from_utf8(read_bytes(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
}

pub(crate) fn decode_image(path: &str) -> PremultipliedImage {
    mln_engine::image::decode_image(&read_bytes(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// A response holding the fixture's bytes.
pub(crate) fn file_response(path: &str) -> Response {
    Response { data: Some(Arc::new(read_bytes(path))), ..Response::default() }
}

/// A response that the resource doesn't exist.
pub(crate) fn not_found() -> Response {
    let mut response = Response::new();
    response.error = Some(Box::new(mln_engine::storage::ResourceError::new(
        mln_engine::storage::response::Reason::NotFound,
        "not found",
    )));
    response
}

// MARK: - Images

/// How many pixels of `a` differ from those of `b`, an image of the same
/// size, by more than a small threshold, which antialiasing stays within.
#[cfg(feature = "sqlite-cache")]
pub(crate) fn differing(a: &PremultipliedImage, b: &PremultipliedImage) -> u64 {
    image_diff::differing_pixels(&a.data, &b.data, a.size.width, a.size.height, 0.1285, None)
}

/// Asserts that `actual` has the size and every pixel of `expected`.
#[track_caller]
pub(crate) fn assert_same(actual: &PremultipliedImage, expected: &PremultipliedImage) {
    assert_eq!(actual.size, expected.size);
    let differing = actual.data.chunks(4).zip(expected.data.chunks(4)).filter(|(a, b)| a != b).count();
    assert_eq!(differing, 0, "{differing} pixels differ");
}

/// The pixel at `x`, `y`.
pub(crate) fn pixel(image: &PremultipliedImage, x: u32, y: u32) -> [u8; 4] {
    let offset = y as usize * image.stride() + x as usize * 4;
    image.data[offset..offset + 4].try_into().expect("four channels")
}

/// The pixel in the image's center.
pub(crate) fn center_pixel(image: &PremultipliedImage) -> [u8; 4] {
    pixel(image, image.size.width / 2, image.size.height / 2)
}

/// A latitude and longitude that are valid.
pub(crate) fn ll(lat: f64, lon: f64) -> mln_style::geo::LatLng {
    mln_style::geo::LatLng::new(lat, lon).expect("a valid latitude and longitude")
}

// MARK: - Devices

/// The device the tests render on: the backend that `MLN_RENDER_BACKEND`
/// names (`webgpu`, `metal`, `vulkan`, `d3d12`, `gl` or `gl-desktop`), or
/// without it the platform's default.
pub(crate) fn test_device() -> Option<Device> {
    let (backend, options) = mln_engine::target::backend_from_env().expect("valid MLN_RENDER_BACKEND")?;
    Some(Device::with_backend(backend, options).expect("a device of MLN_RENDER_BACKEND's backend"))
}

// MARK: - Resource providers

/// The requests that a provider served: each resource's kind and URL.
#[derive(Clone, Default)]
pub(crate) struct Requests(Arc<Mutex<Vec<(Kind, String)>>>);

impl Requests {
    pub(crate) fn push(&self, resource: &Resource) {
        self.0.lock().push((resource.kind, resource.url.clone()));
    }

    pub(crate) fn all(&self) -> Vec<(Kind, String)> {
        self.0.lock().clone()
    }

    /// The URLs of the requests of `kind`.
    pub(crate) fn urls(&self, kind: Kind) -> Vec<String> {
        self.0.lock().iter().filter(|(k, _)| *k == kind).map(|(_, url)| url.clone()).collect()
    }

    pub(crate) fn count(&self, kind: Kind) -> usize {
        self.0.lock().iter().filter(|(k, _)| *k == kind).count()
    }

    pub(crate) fn len(&self) -> usize {
        self.0.lock().len()
    }

    pub(crate) fn clear(&self) {
        self.0.lock().clear();
    }
}

/// Serves every request of `context` with what `answer` makes of its
/// resource, and records it.
pub(crate) fn serve(context: &Context, answer: impl Fn(&Resource) -> Response + Send + Sync + 'static) -> Requests {
    let requests = Requests::default();
    let log = requests.clone();
    context.set_resource_provider(move |request: ResourceRequest| {
        log.push(request.resource());
        let response = answer(request.resource());
        let _ = request.respond(response);
    });
    requests
}

// MARK: - Warnings

/// The warnings logged so far in the test's process, from any thread, each
/// its message followed by ` name=value` for each of its fields; the first
/// call makes the test binary's subscriber record them.
pub(crate) fn warnings() -> Vec<String> {
    static WARNINGS: Mutex<Vec<String>> = Mutex::new(Vec::new());
    #[derive(Default)]
    struct Line {
        message: String,
        fields: String,
    }
    impl tracing::field::Visit for Line {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            if field.name() == "message" {
                self.message = format!("{value:?}");
            } else {
                let _ = write!(self.fields, " {}={value:?}", field.name());
            }
        }

        fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
            if field.name() == "message" {
                value.clone_into(&mut self.message);
            } else {
                let _ = write!(self.fields, " {}={value}", field.name());
            }
        }
    }
    struct Warnings;
    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Warnings {
        fn on_event(&self, event: &tracing::Event<'_>, _cx: tracing_subscriber::layer::Context<'_, S>) {
            if *event.metadata().level() <= tracing::Level::WARN {
                let mut line = Line::default();
                event.record(&mut line);
                WARNINGS.lock().push(format!("{}{}", line.message, line.fields));
            }
        }
    }
    static INSTALL: Once = Once::new();
    INSTALL.call_once(|| {
        use tracing_subscriber::layer::SubscriberExt;
        tracing::subscriber::set_global_default(tracing_subscriber::registry().with(Warnings))
            .expect("the test has no other subscriber");
    });
    WARNINGS.lock().clone()
}

// MARK: - Maps

/// How far a continuous test map's held frame clock moves on after a frame
/// that animates.
pub(crate) const FRAME: Duration = Duration::from_millis(16);

/// How [`StillMap::new`] makes its map.
pub(crate) struct StillOptions {
    pub(crate) size: Size,
    pub(crate) pixel_ratio: f32,
    pub(crate) mode: MapMode,
    pub(crate) registry: Option<Arc<mln_engine::Registry>>,
    pub(crate) context_options: ContextOptions,
    /// Edits the map's options before it is made.
    pub(crate) map: MapOptions,
}

impl Default for StillOptions {
    fn default() -> Self {
        StillOptions {
            size: Size::new(256, 256),
            pixel_ratio: 1.0,
            mode: MapMode::Static,
            registry: None,
            context_options: ContextOptions::default(),
            // The fonts of the machine would make the images differ between
            // machines: the fixtures' glyphs have every label's.
            map: MapOptions { system_fonts: false, local_ideographs: false, ..MapOptions::default() },
        }
    }
}

/// A `Context`, a `Map` on it, and an attached offscreen target, with all
/// `MapEvent`s recorded. Continuous maps hold their frame clock so fades and
/// transitions step deterministically instead of spinning on the wall clock.
pub(crate) struct StillMap {
    pub(crate) map: Map,
    pub(crate) context: Context,
    pub(crate) events: Vec<MapEvent>,
    woken: Arc<(Mutex<bool>, Condvar)>,
    clock: Option<Instant>,
}

impl StillMap {
    /// A static 256 by 256 map at pixel ratio 1.
    pub(crate) fn still() -> StillMap {
        StillMap::new(StillOptions::default())
    }

    /// A continuous 256 by 256 map at pixel ratio 1.
    pub(crate) fn continuous() -> StillMap {
        StillMap::new(StillOptions { mode: MapMode::Continuous, ..StillOptions::default() })
    }

    pub(crate) fn new(options: StillOptions) -> StillMap {
        let context = match &options.registry {
            Some(registry) => Context::with_registry(&options.context_options, Arc::clone(registry)),
            None => mln_rs::context(&options.context_options),
        }
        .expect("a context");
        StillMap::on(context, options)
    }

    /// A map as [`new`](Self::new) makes, on `context`, which may serve its
    /// resources already.
    pub(crate) fn on(context: Context, options: StillOptions) -> StillMap {
        let mut map_options = options.map;
        map_options.size = options.size;
        map_options.scale_factor = f64::from(options.pixel_ratio);
        map_options.map_mode = options.mode;
        let mut map = context.create_map(map_options).expect("a map");
        let woken = Arc::new((Mutex::new(false), Condvar::new()));
        map.set_waker(Some(waker_of(&woken)));
        let clock = (options.mode == MapMode::Continuous).then(|| {
            let now = Instant::now();
            map.frame_clock().hold(Some(now));
            now
        });
        let target = MapTarget::Offscreen { size: options.size, device: test_device() };
        map.set_target(target).expect("the target attaches");
        StillMap { map, context, events: Vec::new(), woken, clock }
    }

    /// Pumps pending resource/worker events into the map and records them.
    pub(crate) fn pump(&mut self) {
        self.map.process_events();
        self.events.extend(self.map.drain_events());
    }

    /// A wake that ends a wait for the map's waker, for the test's own
    /// threads that the map's progress waits on, such as its resource
    /// provider's.
    pub(crate) fn waker(&self) -> Arc<dyn Fn() + Send + Sync> {
        waker_of(&self.woken)
    }

    /// Waits for the map's waker if no event or update is already pending,
    /// then pumps.
    pub(crate) fn wait_wake(&mut self) {
        if !self.map.has_pending_update() {
            self.wait_woken();
        }
        self.pump();
    }

    /// Pumps until `done` holds, waiting for a wake ([`waker`](Self::waker)
    /// or the map's) between checks.
    pub(crate) fn pump_until(&mut self, mut done: impl FnMut(&mut StillMap) -> bool) {
        loop {
            self.pump();
            if done(self) {
                return;
            }
            self.wait_woken();
        }
    }

    /// Waits for a wake if no event is already pending.
    fn wait_woken(&self) {
        let (flag, condvar) = &*self.woken;
        let mut woken = flag.lock();
        if !*woken && !self.map.has_reports() {
            condvar.wait(&mut woken);
        }
        *woken = false;
    }

    /// Moves a continuous map's held frame clock on by `duration`, and asks the
    /// map to repaint at the new time.
    pub(crate) fn advance(&mut self, duration: Duration) {
        let clock = self.clock.as_mut().expect("a continuous map holds its clock");
        *clock += duration;
        self.map.frame_clock().hold(Some(*clock));
        self.map.request_repaint().unwrap();
    }

    /// Loads the style from JSON text, and pumps its events.
    #[track_caller]
    pub(crate) fn load_json(&mut self, json: &str) {
        self.map.set_style_json(json).expect("valid style JSON");
        self.pump();
    }

    /// Loads the style from `url`, waiting until it finishes loading.
    #[track_caller]
    pub(crate) fn load_url(&mut self, url: &str) {
        let start = self.events.len();
        self.map.set_style_url(url);
        loop {
            self.pump();
            for event in &self.events[start..] {
                match event {
                    MapEvent::StyleLoaded => return,
                    MapEvent::LoadingFailed(error) => panic!("style url {url} failed: {error}"),
                    _ => {}
                }
            }
            self.wait_woken();
        }
    }

    /// Jumps the camera to `camera`.
    #[track_caller]
    pub(crate) fn jump(&mut self, camera: CameraOptions) {
        self.map.jump_to(&camera);
        self.pump();
    }

    /// A still image of the static or tile map, once it has loaded what it
    /// needs, or why it failed.
    pub(crate) fn try_render(&mut self) -> Result<PremultipliedImage, Error> {
        let result = self.map.render_still();
        self.pump();
        result
    }

    /// A still image of the static or tile map.
    #[track_caller]
    pub(crate) fn render(&mut self) -> PremultipliedImage {
        self.try_render().unwrap_or_else(|error| panic!("a still image: {error}"))
    }

    /// The pixels of the frame rendered last.
    #[track_caller]
    pub(crate) fn image(&mut self) -> PremultipliedImage {
        self.map.read_pixels().expect("read pixels")
    }

    /// Demands a frame of a continuous map in `mode`.
    #[track_caller]
    pub(crate) fn frame_with(&mut self, mode: DemandMode) -> FrameResult {
        self.pump();
        let result = self.map.render(mode).expect("render frame");
        self.pump();
        result
    }

    /// A frame of a continuous map, drawn even if nothing changed.
    #[track_caller]
    pub(crate) fn frame(&mut self) -> FrameResult {
        self.frame_with(DemandMode::Force)
    }

    /// The status reported for the frame of `result`.
    #[track_caller]
    pub(crate) fn frame_status(&mut self, result: &FrameResult) -> RenderFrameStatus {
        self.pump();
        let drawn = result.frame_generation;
        assert!(drawn > 0, "the frame didn't render");
        self.events
            .iter()
            .rev()
            .find_map(|event| match event {
                MapEvent::RenderFrameFinished(status)
                    if u64::try_from(status.rendering_stats.num_frames) == Ok(drawn) =>
                {
                    Some(status.clone())
                }
                _ => None,
            })
            .expect("the frame's RenderFrameFinished event")
    }

    /// Draws frames of a continuous map until one shows everything loaded with
    /// nothing left to animate, advancing a held clock by [`FRAME`] after each
    /// animating frame.
    #[track_caller]
    pub(crate) fn settle(&mut self) -> FrameResult {
        self.settle_from(DemandMode::IfChanged)
    }

    /// [`settle`](Self::settle), starting with a frame drawn even if nothing
    /// changed.
    #[track_caller]
    pub(crate) fn settle_forced(&mut self) -> FrameResult {
        self.settle_from(DemandMode::Force)
    }

    #[track_caller]
    fn settle_from(&mut self, mut mode: DemandMode) -> FrameResult {
        loop {
            self.pump();
            let result = self.map.render(mode).expect("render frame");
            self.pump();
            if result.disposition == FrameDisposition::Rendered {
                if result.mode == RenderMode::Full && !result.needs_repaint && !self.map.has_pending_update() {
                    return result;
                }
                if result.needs_repaint && self.clock.is_some() {
                    self.advance(FRAME);
                    mode = DemandMode::IfChanged;
                    continue;
                }
                if self.map.has_pending_update() {
                    mode = DemandMode::IfChanged;
                    continue;
                }
            }
            mode = DemandMode::IfChanged;
            self.wait_wake();
        }
    }

    /// The features drawn in `geometry` in the last frame.
    #[track_caller]
    pub(crate) fn query(&mut self, geometry: &RenderedQueryGeometry, options: &RenderedQueryOptions) -> Vec<Feature> {
        self.map.query_rendered_features(geometry, options).expect("rendered query")
    }

    /// The features drawn at `x`, `y` in the last frame.
    #[track_caller]
    pub(crate) fn query_point(&mut self, x: f64, y: f64, options: &RenderedQueryOptions) -> Vec<Feature> {
        self.query(&RenderedQueryGeometry::Point(ScreenCoordinate::new(x, y)), options)
    }

    /// The features of the source `source_id` in its loaded tiles.
    #[track_caller]
    pub(crate) fn query_source(&mut self, source_id: &str, options: &SourceQueryOptions) -> Vec<Feature> {
        self.map.query_source_features(source_id, options).expect("source query")
    }

    /// A filter parsed from JSON against the map's registry.
    pub(crate) fn filter(&self, json: &str) -> mln_style::filter::Filter {
        let value: serde_json::Value = serde_json::from_str(json).expect("filter JSON");
        let mut error = mln_style::conversion::Error::default();
        mln_style::filter::convert_filter(
            &mln_style::conversion::Convertible::from(&value),
            self.map.registry().functions(),
            &mut error,
        )
        .unwrap_or_else(|| panic!("filter: {}", error.message))
    }
}

/// A wake that sets `woken`'s flag and wakes its waiters.
fn waker_of(woken: &Arc<(Mutex<bool>, Condvar)>) -> Arc<dyn Fn() + Send + Sync> {
    let woken = Arc::clone(woken);
    Arc::new(move || {
        *woken.0.lock() = true;
        woken.1.notify_all();
    })
}

/// Waits for the next value from `receiver`.
#[cfg(feature = "sqlite-cache")]
#[track_caller]
pub(crate) fn recv<T>(receiver: &std::sync::mpsc::Receiver<T>) -> T {
    receiver.recv().expect("a sender sends")
}
