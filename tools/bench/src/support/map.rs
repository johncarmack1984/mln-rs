//! A unified engine map drawn on the calling thread, which the scenario
//! drives one step at a time: frames on a frame clock of its own, and waits
//! for the map's background work to finish, so the frames a scenario draws
//! and what each has loaded are the same on every run and every machine.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

pub(crate) use mln_bench_workload::paths::{tile_at, tile_center};
use mln_engine::RenderMode;
use mln_engine::camera::{
    BearingLimit, CameraOptions, CameraSettingsOptions, CameraUpdate, CameraUpdateMode, PitchLimit,
};
use mln_engine::exec::pool::Pool;
use mln_engine::map::{MapEvent, MapMode};
use mln_engine::storage::FileSource;
use mln_engine::tile::feature::Feature;
use mln_gfx::rendering_stats::RenderingStats;
use mln_rs::{
    BackendRef, BackendType, BuiltinSourcesExt, Context, DemandMode, Device, DeviceOptions, FeatureState,
    FeatureStateSelector, FrameDisposition, GeoJsonSourceOptions, LocalTarget, Map, MapOptions, MapTarget,
    RenderedQueryGeometry, RenderedQueryOptions, parse_geojson,
};
use mln_style::feature::Identifier;
use mln_style::geo::LatLngBounds;
use mln_style::image::StyleImage;
use mln_style::size::Size;
use mln_wgpu::bench::PipelineStatistics;

use super::fixtures::Fixtures;
use crate::environment::Gpu;
use crate::scenario::Bench;

/// The interval of the frame clock: a 60 Hz display's.
const FRAME_INTERVAL: Duration = Duration::from_nanos(16_666_667);

/// How many frames [`HeadlessMap::settle`], [`HeadlessMap::load`], and
/// [`HeadlessMap::render_still`] may draw: a guard against a map that never
/// completes.
const FRAME_LIMIT: u64 = 10_000;

/// The device the tests render on: the backend that `MLN_RENDER_BACKEND`
/// names, or WebGPU. `gl` names OpenGL ES, and `gl-desktop` desktop OpenGL.
fn harness_device() -> Device {
    let (backend, options) = mln_engine::target::backend_from_env()
        .expect("valid MLN_RENDER_BACKEND")
        .unwrap_or((BackendType::WebGPU, DeviceOptions::default()));
    Device::with_backend(backend, options).expect("a device")
}

/// The GPU device a map draws on, and the pool its background work runs
/// on. Making the device is the part of a map's start that a scenario
/// leaves out.
///
/// The pool has no threads: the map's background work (file reads, tile
/// layout, glyph and sprite parsing, GeoJSON slicing) runs on the calling
/// thread when the scenario waits for it, one task after another in the
/// same order on every run, as in the browser.
pub(crate) struct Frontend {
    size: Size,
    device: Device,
    pool: Pool,
    /// The times work arrived at the pool while none was queued.
    arrivals: Arc<AtomicU64>,
    /// What the GPU's pipeline has run for the frames so far, where the
    /// device counts it.
    pipeline: std::cell::Cell<Option<PipelineStatistics>>,
}

impl Frontend {
    /// A frontend of `size` at pixel ratio 1, on the device the tests
    /// render on: the backend `MLN_RENDER_BACKEND` names, or WebGPU.
    pub(crate) fn new(size: Size) -> Frontend {
        let pool = Pool::local();
        let arrivals = Arc::new(AtomicU64::new(0));
        let counter = Arc::clone(&arrivals);
        pool.set_waker(Some(Arc::new(move || {
            counter.fetch_add(1, Ordering::Relaxed);
        })));
        Frontend { size, device: harness_device(), pool, arrivals, pipeline: std::cell::Cell::new(None) }
    }

    /// The pool a file source for the map should run its reads on, so that
    /// waiting for the map's work runs them too.
    pub(crate) fn pool(&self) -> &Pool {
        &self.pool
    }

    /// The device the frontend draws on, which other maps' targets can share.
    pub(crate) fn device(&self) -> Device {
        self.device.clone()
    }

    /// The device the frontend draws on, described.
    pub(crate) fn gpu(&self) -> Gpu {
        // A target of the device's backend describes it.
        let target = LocalTarget::offscreen(Some(self.device.clone()), Size::new(1, 1)).expect("a target");
        match target.backend() {
            #[cfg(target_vendor = "apple")]
            BackendRef::Metal(metal) => {
                Gpu { name: metal.device().name(), backend: "Metal".to_owned(), software: false }
            }
            #[cfg(not(any(all(target_vendor = "apple", not(target_os = "macos")), target_family = "wasm")))]
            BackendRef::Vulkan(vulkan) => {
                Gpu { name: vulkan.device_name(), backend: "Vulkan".to_owned(), software: vulkan.is_software_device() }
            }
            #[cfg(windows)]
            BackendRef::D3d12(d3d12) => Gpu {
                name: d3d12.device().adapter_name().to_owned(),
                backend: "D3D12".to_owned(),
                software: d3d12.device().is_software(),
            },
            BackendRef::Gl(gl) => {
                let name = gl.renderer_name();
                let lower = name.to_lowercase();
                let software = ["llvmpipe", "softpipe", "swiftshader"].iter().any(|s| lower.contains(s));
                Gpu { name, backend: "OpenGL".to_owned(), software }
            }
            BackendRef::WebGpu(webgpu) => {
                let info = webgpu.device().adapter_info();
                let lower = info.name.to_lowercase();
                let software = info.device_type == wgpu::DeviceType::Cpu
                    || ["llvmpipe", "lavapipe", "swiftshader", "software", "warp"].iter().any(|s| lower.contains(s));
                Gpu { name: info.name, backend: format!("WebGPU on {:?}", info.backend), software }
            }
            _ => panic!("a device of no known backend"),
        }
    }
}

/// How a frame went.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FrameStatus {
    /// Whether everything the frame shows had loaded.
    pub(crate) mode: RenderMode,
    /// Whether the map changes after the frame without new commands: a
    /// transition runs, or the symbols wait for a placement.
    pub(crate) needs_repaint: bool,
}

/// A unified [`mln_engine::Map`] over the fixtures or another file source,
/// driven synchronously on the calling thread.
///
/// Nothing runs on its own: the map's commands, its renderer, its workers'
/// tasks and its handling of the workers' results run only on the scenario's
/// thread, when it draws a frame ([`draw_frame`](Self::draw_frame)) or waits
/// for the map's background work ([`wait_for_workers`](Self::wait_for_workers)),
/// or does both until the map is loaded ([`load`](Self::load),
/// [`settle`](Self::settle), [`render_still`](Self::render_still)). A frame
/// drawn after a wait has everything the frames before it asked for, so a map
/// loads in the same steps on every run. Each continuous frame is one tick of
/// a frame clock that only frames advance, which places and fades symbols and
/// runs transitions as a 60 Hz display would, however long a frame took.
pub(crate) struct HeadlessMap {
    // Drop the map and its attached renderer/target before the frontend's device and pool.
    map: Map,
    frontend: Frontend,
    /// The first resource that the map failed to load, which its event
    /// reported.
    failure: Option<String>,
    frames: u64,
    incomplete: u64,
    /// The time of the next frame, which the map's frame clock holds.
    clock: Instant,
    /// [`background_work`](Self::background_work) when the pool was last
    /// emptied.
    drained: u64,
}

impl HeadlessMap {
    /// A map in `mode`, the frontend's size, whose resources come from
    /// `file_source`, with an offscreen target on the frontend's device. Make
    /// `file_source` run on [`Frontend::pool`].
    pub(crate) fn new(frontend: Frontend, mode: MapMode, file_source: Arc<dyn FileSource>) -> HeadlessMap {
        Self::with_registry(frontend, mode, file_source, mln_rs::registry())
    }

    /// Like [`new`](Self::new), but with a custom [`mln_engine::Registry`].
    pub(crate) fn with_registry(
        frontend: Frontend,
        mode: MapMode,
        file_source: Arc<dyn FileSource>,
        registry: Arc<mln_engine::Registry>,
    ) -> HeadlessMap {
        let context = Context::with_pool_and_file_source(registry, frontend.pool.clone(), file_source);
        let size = frontend.size;
        let options = MapOptions {
            map_mode: mode,
            size,
            scale_factor: 1.0,
            // The fonts of the machine would make the work differ between
            // machines: the snapshot's glyphs have every label's.
            system_fonts: false,
            local_ideographs: false,
            ..MapOptions::default()
        };
        let mut map = context.create_map(options).expect("a map");
        map.set_camera_settings(&CameraSettingsOptions {
            max_pitch: Some(PitchLimit::Fixed(60.0)),
            bearing: Some(BearingLimit::Free),
            elasticity: Some(mln_rs::CameraElasticity::NONE),
            ..CameraSettingsOptions::default()
        })
        .expect("fixed bench bounds");
        let target = MapTarget::Offscreen { size, device: Some(frontend.device()) };
        map.set_target(target).expect("an offscreen target");
        let clock = Instant::now();
        HeadlessMap { map, frontend, failure: None, frames: 0, incomplete: 0, clock, drained: 0 }
    }

    /// A map as [`new`](Self::new) makes, over the fixtures, on a new
    /// frontend of `size`, at `camera`, loading `style`, such as
    /// [`Snapshot::style`](mln_bench_workload::Snapshot::style). Records the frontend's device in `bench`.
    pub(crate) fn open(
        bench: &mut Bench,
        fixtures: &Fixtures,
        size: Size,
        mode: MapMode,
        style: &str,
        camera: &CameraOptions,
    ) -> HeadlessMap {
        Self::open_with_registry(bench, fixtures, size, mode, style, camera, mln_rs::registry())
    }

    /// Like [`open`](Self::open), using a custom [`mln_engine::Registry`].
    pub(crate) fn open_with_registry(
        bench: &mut Bench,
        fixtures: &Fixtures,
        size: Size,
        mode: MapMode,
        style: &str,
        camera: &CameraOptions,
        registry: Arc<mln_engine::Registry>,
    ) -> HeadlessMap {
        let frontend = Frontend::new(size);
        bench.gpu = Some(frontend.gpu());
        let file_source = fixtures.file_source(frontend.pool());
        let mut map = HeadlessMap::with_registry(frontend, mode, file_source, registry);
        map.jump(camera);
        map.load_style_json(style);
        map
    }

    /// Drains pending tile replies and map events, recording the first load
    /// failure. Returns whether any reports or map events were processed.
    fn drain_events(&mut self) -> bool {
        let had_reports = self.map.has_reports();
        let events = self.map.drain_events();
        let had_events = !events.is_empty();
        for event in events {
            if let MapEvent::LoadingFailed(error) = event {
                self.failure.get_or_insert_with(|| error.to_string());
            }
        }
        had_reports || had_events
    }

    /// Lets the camera tilt up to `degrees`.
    pub(crate) fn set_max_pitch(&mut self, degrees: f64) {
        self.map
            .set_camera_settings(&CameraSettingsOptions {
                max_pitch: Some(PitchLimit::Fixed(degrees)),
                ..CameraSettingsOptions::default()
            })
            .expect("a pitch limit");
    }

    pub(crate) fn jump(&mut self, camera: &CameraOptions) {
        let update = CameraUpdate { mode: CameraUpdateMode::Jump, camera: *camera, ..CameraUpdate::default() };
        self.map.update_camera(&update);
    }

    /// Loads the style from JSON text. The style's resources load while the
    /// scenario draws and waits.
    pub(crate) fn load_style_json(&mut self, style: &str) {
        self.map.set_style_json(style).expect("a style");
    }

    /// Loads the style from `url`, which loads while the scenario draws and
    /// waits.
    pub(crate) fn load_style_url(&mut self, url: &str) {
        self.map.set_style_url(url);
    }

    /// Adds a layer to the style from its JSON.
    pub(crate) fn add_layer_json(&mut self, json: &str) {
        self.map.add_style_layer_json(json, None).expect("a layer");
    }

    pub(crate) fn remove_layer(&mut self, id: &str) {
        self.map.remove_style_layer(id).expect("a layer");
    }

    /// Sets a layer's property to a JSON value.
    pub(crate) fn set_layer_property(&mut self, layer: &str, name: &str, json: &str) {
        self.map.set_style_layer_property(layer, name, json).expect("a layer property");
    }

    /// Sets the state of the feature `feature_id` of the source `source_id`.
    pub(crate) fn set_feature_state(&mut self, source_id: &str, feature_id: &str, state: FeatureState) {
        let selector = FeatureStateSelector::feature(source_id, Identifier::String(feature_id.to_owned()));
        self.map.set_feature_state(&selector, state).expect("a feature state");
    }

    pub(crate) fn add_image(&mut self, image: StyleImage) {
        self.map.set_style_image(image).expect("an image");
    }

    /// The bounds of the view at `camera`.
    pub(crate) fn lat_lng_bounds_for_camera(&self, camera: &CameraOptions) -> LatLngBounds {
        self.map.lat_lng_bounds_for_camera_unwrapped(camera).expect("the view's bounds")
    }

    /// The features that the last frame drew in `geometry`, of every layer.
    pub(crate) fn query_rendered_features(&mut self, geometry: &RenderedQueryGeometry) -> Vec<Feature> {
        let options = RenderedQueryOptions::default();
        self.map.query_rendered_features(geometry, &options).expect("a rendered-feature query")
    }

    /// What the GPU's pipeline has run for the map's frames so far, where
    /// the device counts it: on WebGPU on Vulkan or D3D12.
    pub(crate) fn pipeline_statistics(&self) -> Option<PipelineStatistics> {
        self.frontend.pipeline.get()
    }

    /// Declares in `bench` what the GPU's pipeline ran since it ran `since`,
    /// where the device counts it: `gpu_vertex_shader_invocations`,
    /// `gpu_primitives` (those its clipper passed on) and
    /// `gpu_fragment_shader_invocations`.
    pub(crate) fn count_pipeline(&self, bench: &mut Bench, since: Option<PipelineStatistics>) {
        let (Some(now), Some(since)) = (self.pipeline_statistics(), since) else { return };
        bench.count("gpu_vertex_shader_invocations", now.vertex_shader_invocations - since.vertex_shader_invocations);
        bench.count("gpu_primitives", now.primitives - since.primitives);
        bench.count(
            "gpu_fragment_shader_invocations",
            now.fragment_shader_invocations - since.fragment_shader_invocations,
        );
    }

    /// How many times background work has arrived at the map's idle pool
    /// so far: unchanged while the map starts none.
    pub(crate) fn background_work(&self) -> u64 {
        self.frontend.arrivals.load(Ordering::Relaxed)
    }

    /// The frames drawn so far.
    pub(crate) fn frames(&self) -> u64 {
        self.frames
    }

    /// The frames drawn so far with something the view needs missing.
    pub(crate) fn frames_incomplete(&self) -> u64 {
        self.incomplete
    }

    /// Runs the map's background work, and what it sends back to the map
    /// and its renderer, until none is left. Returns whether there was any.
    pub(crate) fn wait_for_workers(&mut self) -> bool {
        let mut any = self.background_work() != self.drained;
        loop {
            // Read before the pool runs: work that arrives once it's empty,
            // even before `run_all` returns, changes the count.
            let arrived = self.background_work();
            self.frontend.pool.run_all();
            let drained = self.drain_events();
            if self.background_work() == arrived {
                self.drained = arrived;
                self.check_failures();
                return any || drained;
            }
            any = true;
        }
    }

    /// Draws a frame of a continuous map at the next tick of its frame
    /// clock, and waits for the GPU to finish it, as a host does before
    /// presenting a frame. Processes ready events first, but doesn't wait for
    /// the workers. Returns how the frame went.
    pub(crate) fn draw_frame(&mut self) -> FrameStatus {
        self.map.hold_frame_clock(self.clock);
        self.clock += FRAME_INTERVAL;
        // An update at this frame's time, whether or not the map had one.
        self.map.request_repaint().expect("a repaint");
        let result = self.map.render(DemandMode::Force).expect("a frame render");
        assert_eq!(result.disposition, FrameDisposition::Rendered, "the frame renders");
        self.wait_for_gpu();
        self.frames += 1;
        if result.mode != RenderMode::Full {
            self.incomplete += 1;
        }
        FrameStatus { mode: result.mode, needs_repaint: result.needs_repaint }
    }

    /// Waits for the GPU to finish the frame drawn last: the native backends
    /// submit it without waiting, and WebGPU leaves it to the device.
    fn wait_for_gpu(&mut self) {
        let Device::WebGpu(device) = &self.frontend.device else {
            self.map.finish_gpu_work();
            return;
        };
        device.device().poll(wgpu::PollType::wait_indefinitely()).expect("the GPU finishes the frame");
        if let Some(ran) = mln_wgpu::bench::take_pipeline_statistics() {
            let total = self.frontend.pipeline.get().unwrap_or_default();
            self.frontend.pipeline.set(Some(PipelineStatistics {
                vertex_shader_invocations: total.vertex_shader_invocations + ran.vertex_shader_invocations,
                primitives: total.primitives + ran.primitives,
                fragment_shader_invocations: total.fragment_shader_invocations + ran.fragment_shader_invocations,
            }));
        }
    }

    /// Draws frames, waiting for the workers before each, until one shows
    /// the view complete. Returns how many it drew.
    pub(crate) fn load(&mut self) -> u64 {
        let start = self.frames();
        loop {
            self.wait_for_workers();
            if self.draw_frame().mode == RenderMode::Full {
                return self.frames() - start;
            }
            assert!(self.frames() - start < FRAME_LIMIT, "the view isn't complete after {FRAME_LIMIT} frames");
        }
    }

    /// When the map changes next on its own, as when a symbol placement is
    /// due.
    fn repaint_at(&self) -> Option<Instant> {
        self.map.repaint_at()
    }

    /// Draws frames, waiting for the workers before each, until one shows
    /// the view complete with nothing left to animate, such as symbols
    /// fading in. When the map changes next on its own, as when a symbol
    /// placement is due, the clock skips to the frame then, as a host's
    /// display would draw nothing until it. Returns how many it drew.
    pub(crate) fn settle(&mut self) -> u64 {
        let start = self.frames();
        loop {
            self.wait_for_workers();
            let status = self.draw_frame();
            if status.mode == RenderMode::Full {
                if let Some(at) = self.repaint_at() {
                    while self.clock < at {
                        self.clock += FRAME_INTERVAL;
                    }
                    continue;
                }
                if !status.needs_repaint {
                    return self.frames() - start;
                }
            }
            assert!(self.frames() - start < FRAME_LIMIT, "the view isn't settled after {FRAME_LIMIT} frames");
        }
    }

    /// Renders a still image of a static or tile map, waiting for the
    /// workers between the renderer's updates, and reads it back from the
    /// GPU.
    pub(crate) fn render_still(&mut self) -> mln_style::bitmap::PremultipliedImage {
        self.map.request_still_image().expect("a still image starts");
        for _ in 0..FRAME_LIMIT {
            self.wait_for_workers();
            if let Some(outcome) = self.map.take_still_image() {
                outcome.expect("a still image");
                return self.image();
            }
            let _ = self.map.render(DemandMode::IfChanged).expect("a still frame render");
            self.drain_events();
            self.check_failures();
            if let Some(outcome) = self.map.take_still_image() {
                outcome.expect("a still image");
                return self.image();
            }
        }
        panic!("the still image didn't finish after {FRAME_LIMIT} frames");
    }

    /// Adds a GeoJSON source `id`, with the default options, holding the
    /// GeoJSON text `json`, as [`set_geojson`](Self::set_geojson) does.
    pub(crate) fn add_geojson_source(&mut self, id: &str, json: &str) {
        let data = parse_geojson(json).expect("GeoJSON");
        self.map.add_geojson_source(id, data, &GeoJsonSourceOptions::default()).expect("a GeoJSON source");
    }

    /// Replaces the data of the GeoJSON source `id` with the GeoJSON text
    /// `json`: parses it, indexes it for tiling in the map's world mapping,
    /// and installs it on the source. The source's tiles are cut on the map's
    /// pool.
    pub(crate) fn set_geojson(&mut self, id: &str, json: &str) {
        let data = parse_geojson(json).expect("GeoJSON");
        self.map.set_geojson_source_data(id, data).expect("GeoJSON that tiles");
    }

    /// The rendering stats of the map's renderer: what it has made and
    /// drawn so far, and holds.
    fn rendering_stats(&self) -> RenderingStats {
        self.map.rendering_stats()
    }

    /// The vertex and index buffers the GPU held after the last frame.
    pub(crate) fn gpu_buffer_bytes(&self) -> u64 {
        let stats = self.rendering_stats();
        (stats.mem_vertex_buffers + stats.mem_index_buffers) as u64
    }

    /// The draw calls the renderer has made so far, those into terrain's
    /// drapes included.
    pub(crate) fn draw_calls(&self) -> u64 {
        self.rendering_stats().total_draw_calls
    }

    /// The textures and buffers the renderer has made on the GPU so far.
    pub(crate) fn gpu_objects_created(&self) -> u64 {
        let stats = self.rendering_stats();
        stats.num_created_textures + stats.total_buffer_objs
    }

    /// The last frame, read back from the GPU.
    pub(crate) fn image(&mut self) -> mln_style::bitmap::PremultipliedImage {
        self.map.read_pixels().expect("the frame's pixels")
    }

    /// Writes the last frame as a PNG to `path`.
    pub(crate) fn save_image(&mut self, path: &Path) {
        save_png(&self.image(), path);
    }

    /// Fails the scenario if the map failed to load something.
    fn check_failures(&self) {
        if let Some(failure) = &self.failure {
            panic!("the map failed to load: {failure}");
        }
    }

    /// Whether the map's style has terrain.
    fn has_terrain(&self) -> bool {
        self.map.style_root_property("terrain").expect("the terrain").is_some()
    }
}

/// What a map's 3D terrain drew and held over the frames a scenario
/// measured, from the rendering stats after each
/// ([`frame`](Self::frame)).
#[derive(Default)]
pub(crate) struct Drapes {
    drawn: u64,
    most: u64,
    most_bytes: u64,
}

impl Drapes {
    /// Adds what `map`'s last frame drew of its drapes, and what they hold.
    pub(crate) fn frame(&mut self, map: &HeadlessMap) {
        let terrain = map.rendering_stats().terrain;
        self.drawn += terrain.drapes_drawn as u64;
        self.most = self.most.max(terrain.drapes as u64);
        self.most_bytes = self.most_bytes.max(terrain.mem_drapes as u64);
    }

    /// Declares in `bench`, where `map`'s style has terrain, the drapes the
    /// frames drew, `drapes_drawn`; the most drapes held after any of them,
    /// `drapes`; and the most bytes their textures held, `gpu_drapes`.
    pub(crate) fn declare(&self, bench: &mut Bench, map: &HeadlessMap) {
        if !map.has_terrain() {
            return;
        }
        bench.count("drapes_drawn", self.drawn);
        bench.count("drapes", self.most);
        bench.bytes("gpu_drapes", self.most_bytes);
    }
}

/// Writes `image` as a PNG to `path`.
pub(crate) fn save_png(image: &mln_style::bitmap::PremultipliedImage, path: &Path) {
    std::fs::write(path, mln_engine::image::encode_png(image))
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
}
