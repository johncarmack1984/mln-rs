use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use mln_engine::map::MapMode;
use mln_engine::storage::Response;
use mln_runtime::{
    Applied, AttachOptions, BackendType, DemandMode, DemandOrigin, Device, DeviceOptions, Error, ErrorKind,
    FrameDemand, FrameResult, Map, MapOptions, RenderTarget, Reply, ResourceRequest, Runtime, RuntimeEvent,
    RuntimeOptions, Wake,
};
use mln_style::bitmap::PremultipliedImage;
use mln_style::size::Size;
use parking_lot::{Condvar, Mutex};

pub(crate) mod lends;

pub(crate) const EMPTY_STYLE: &str = r#"{"version":8,"sources":{},"layers":[]}"#;

pub(crate) fn online_options() -> RuntimeOptions {
    RuntimeOptions { network_status: Some(Arc::new(mln_runtime::NetworkStatus::new())), ..RuntimeOptions::default() }
}

pub(crate) fn runtime() -> TestRuntime {
    TestRuntime(Runtime::new(&online_options()).unwrap())
}

/// A runtime that shuts down fully when the test ends: once every map, and
/// every render session that holds one, has let go, which a dropped handle
/// only starts. A session still freeing its GPU objects when the test binary
/// exits can call into a Vulkan layer or driver that the exit unloaded.
pub(crate) struct TestRuntime(pub(crate) Runtime);

impl std::ops::Deref for TestRuntime {
    type Target = Runtime;

    fn deref(&self) -> &Runtime {
        &self.0
    }
}

impl Drop for TestRuntime {
    fn drop(&mut self) {
        if std::thread::panicking() {
            return;
        }
        loop {
            let (reply, released) = ReplyWaiter::pair();
            match self.0.release(reply) {
                Ok(()) => {
                    released.wait().expect("the runtime shuts down");
                    return;
                }
                // Refused while a map, or a session holding one, hasn't
                // let go yet, which nothing reports: a test that leaks one
                // hangs here.
                Err(error) if error.message.contains("maps first") => std::thread::yield_now(),
                // Released by the test already.
                Err(_) => return,
            }
        }
    }
}

pub(crate) fn map_options() -> MapOptions {
    MapOptions {
        map: mln_engine::map::MapOptions { size: Size::new(256, 256), ..Default::default() },
        ..Default::default()
    }
}

#[track_caller]
pub(crate) fn create_map(runtime: &Runtime, options: MapOptions) -> (Map, ReplyWaiter<Applied>) {
    let (reply, created) = ReplyWaiter::pair();
    let map = runtime.create_map(options, reply).unwrap();
    (map, created)
}

#[track_caller]
pub(crate) fn map_with(runtime: &Runtime, options: MapOptions) -> Map {
    let (map, created) = create_map(runtime, options);
    created.wait().unwrap();
    map
}

/// A map that the runtime has built.
pub(crate) fn map(runtime: &Runtime) -> Map {
    map_with(runtime, map_options())
}

/// A style of one background of `color`, whose changes don't transition.
pub(crate) fn solid_style(color: &str) -> String {
    format!(
        r#"{{"version":8,"transition":{{"duration":0,"delay":0}},"sources":{{}},"layers":[{{"id":"bg","type":"background","paint":{{"background-color":"{color}"}}}}]}}"#
    )
}

/// A 256 by 256 map of `mode` that draws [`solid_style`]'s `color`. A
/// session that attaches sizes it to its target.
pub(crate) fn solid_map(runtime: &Runtime, mode: MapMode, color: &str) -> Map {
    let options = MapOptions {
        map: mln_engine::map::MapOptions { size: Size::new(256, 256), map_mode: mode, ..Default::default() },
        ..Default::default()
    };
    let map = map_with(runtime, options);
    wait(|r| map.set_style_json(solid_style(color), r));
    map
}

/// The backend that `MLN_RENDER_BACKEND` names (`webgpu`, `metal`, `vulkan`,
/// `d3d12`, `gl` or `gl-desktop`), with the options its devices are made
/// with, or `None` without it.
pub(crate) fn selected_backend() -> Option<(BackendType, DeviceOptions)> {
    mln_engine::target::backend_from_env().expect("valid MLN_RENDER_BACKEND")
}

/// Whether the tests may make devices of `backend`: without
/// `MLN_RENDER_BACKEND`, every backend, and with it, the one it names.
pub(crate) fn backend_selected(backend: BackendType) -> bool {
    selected_backend().is_none_or(|(selected, _)| selected == backend)
}

/// The device the tests render on: one of the backend that
/// `MLN_RENDER_BACKEND` names, or without it `None`, the platform's default.
pub(crate) fn test_device() -> Option<Device> {
    let (backend, options) = selected_backend()?;
    Some(Device::with_backend(backend, options).expect("a device of MLN_RENDER_BACKEND's backend"))
}

/// An offscreen target of `size` on [`test_device`].
pub(crate) fn offscreen(size: Size) -> RenderTarget {
    RenderTarget::Offscreen { size, device: test_device() }
}

/// A device of `backend`, or `None` where this build, machine, or
/// `MLN_RENDER_BACKEND` leaves it out.
pub(crate) fn device_of(backend: BackendType) -> Option<Device> {
    device_with(backend, DeviceOptions::default())
}

/// A device of `backend` made with `options`, or `None` where this build,
/// machine, or `MLN_RENDER_BACKEND` leaves it out.
pub(crate) fn device_with(backend: BackendType, options: DeviceOptions) -> Option<Device> {
    if !backend_selected(backend) {
        return None;
    }
    match Device::with_backend(backend, options) {
        Ok(device) => Some(device),
        Err(error) if error.kind == ErrorKind::Unsupported => {
            eprintln!("skipped: no {backend:?} device with {options:?}: {error}");
            None
        }
        Err(error) => panic!("a {backend:?} device with {options:?}: {error}"),
    }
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

/// The premultiplied RGBA of the center pixel of the frame that `map`
/// rendered last.
#[track_caller]
pub(crate) fn drawn_center(map: &Map) -> [u8; 4] {
    center_pixel(&wait(|r| map.read_texture(r)))
}

/// A style centered on 10° N, 20° E at zoom 12 and pitch 60, over the
/// terrain of [`serve_level_dem`]'s tiles.
pub(crate) const LEVEL_TERRAIN_STYLE: &str = r##"{"version":8,"center":[20,10],"zoom":12,"pitch":60,"terrain":{"source":"dem"},"sources":{"dem":{"type":"raster-dem","tiles":["custom://dem/{z}/{x}/{y}.png"],"maxzoom":0}},"layers":[{"id":"bg","type":"background","paint":{"background-color":"#ff0000"}}]}"##;

/// Answers every resource request of `runtime` with a DEM tile of ground
/// 1000 m high everywhere, in the Mapbox encoding:
/// (1 · 65536 + 173 · 256 + 176) · 0.1 − 10000.
pub(crate) fn serve_level_dem(runtime: &Runtime) {
    let mut dem = PremultipliedImage::new(Size::new(4, 4));
    for pixel in dem.data.as_chunks_mut::<4>().0 {
        pixel.copy_from_slice(&[1, 173, 176, 255]);
    }
    let dem = Arc::new(mln_engine::image::encode_png(&dem));
    wait(|r| {
        runtime.set_resource_provider(
            move |request: ResourceRequest| {
                let _ = request.respond(Response { data: Some(Arc::clone(&dem)), ..Response::default() });
            },
            r,
        )
    });
}

/// A 256 by 256 still map of [`LEVEL_TERRAIN_STYLE`] on `runtime`, which
/// [`serve_level_dem`] serves, whose center the terrain doesn't clamp, so
/// it stays at sea level, with an attached offscreen target. It has drawn none
/// yet.
pub(crate) fn level_terrain_map(runtime: &Runtime) -> Map {
    let options = MapOptions {
        map: mln_engine::map::MapOptions {
            size: Size::new(256, 256),
            map_mode: MapMode::Static,
            center_clamped_to_ground: false,
            ..Default::default()
        },
        ..Default::default()
    };
    let map = map_with(runtime, options);
    wait(|r| map.set_style_json(LEVEL_TERRAIN_STYLE, r));
    wait(|r| map.attach_target(offscreen(Size::new(256, 256)), AttachOptions::default(), r));
    map
}

/// A receiver paired with a [`Reply`] for tests that inspect or await an
/// asynchronous command's result later.
pub(crate) struct ReplyWaiter<T>(std::sync::mpsc::Receiver<Result<T, Error>>);

impl<T: Send + 'static> ReplyWaiter<T> {
    pub(crate) fn pair() -> (Reply<T>, Self) {
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        let reply = Reply::callback(move |result| {
            let _ = sender.send(result);
        });
        (reply, Self(receiver))
    }

    #[track_caller]
    pub(crate) fn wait(self) -> Result<T, Error> {
        self.0.recv().expect("the reply completes")
    }

    pub(crate) fn try_recv(&self) -> Result<Result<T, Error>, std::sync::mpsc::TryRecvError> {
        self.0.try_recv()
    }
}

/// Sends a command whose completion the test will check later.
#[track_caller]
pub(crate) fn start<T: Send + 'static>(f: impl FnOnce(Reply<T>) -> Result<(), Error>) -> ReplyWaiter<T> {
    let (reply, waiter) = ReplyWaiter::pair();
    f(reply).unwrap();
    waiter
}

/// Sends a command with a fresh [`Reply`] and returns its completion result.
#[track_caller]
pub(crate) fn send<T: Send + 'static>(f: impl FnOnce(Reply<T>) -> Result<(), Error>) -> Result<T, Error> {
    let (reply, waiter) = ReplyWaiter::pair();
    f(reply)?;
    waiter.wait()
}

/// The result of a command that was sent.
#[track_caller]
pub(crate) fn wait<T: Send + 'static>(f: impl FnOnce(Reply<T>) -> Result<(), Error>) -> T {
    send(f).unwrap()
}

/// The error a command that was sent completes with.
#[track_caller]
pub(crate) fn wait_err<T: Send + 'static + std::fmt::Debug>(f: impl FnOnce(Reply<T>) -> Result<(), Error>) -> Error {
    start(f).wait().unwrap_err()
}

/// Waits until `done` holds, polling it between other threads' turns, for a
/// state that no event reports. It has no deadline: nextest ends a test that
/// hangs.
pub(crate) fn eventually(mut done: impl FnMut() -> bool) {
    while !done() {
        std::thread::yield_now();
    }
}

/// A count that callbacks add to and tests wait on, such as the calls of a
/// wake.
#[derive(Clone, Default)]
pub(crate) struct Count(Arc<(Mutex<usize>, Condvar)>);

impl Count {
    pub(crate) fn add(&self) {
        let (count, changed) = &*self.0;
        *count.lock() += 1;
        changed.notify_all();
    }

    pub(crate) fn get(&self) -> usize {
        *self.0.0.lock()
    }

    /// Waits until the count reaches `count`.
    pub(crate) fn wait_for(&self, count: usize) {
        let (counted, changed) = &*self.0;
        let mut counted = counted.lock();
        while *counted < count {
            changed.wait(&mut counted);
        }
    }

    /// A wake that adds to the count, after it calls `inner`.
    pub(crate) fn wake_after(&self, inner: Option<Wake>) -> Wake {
        let count = self.clone();
        Arc::new(move || {
            if let Some(inner) = &inner {
                inner();
            }
            count.add();
        })
    }

    /// A wake that adds to the count.
    pub(crate) fn wake(&self) -> Wake {
        self.wake_after(None)
    }
}

/// Waits until `done` holds, checking it again each time `count` grows: for
/// a state that only the events that `count` counts change.
pub(crate) fn until(count: &Count, mut done: impl FnMut() -> bool) {
    loop {
        let seen = count.get();
        if done() {
            return;
        }
        count.wait_for(seen + 1);
    }
}

/// A map with an attached render target whose frame wake counts its calls, so
/// that a test can wait for its frame results.
pub(crate) struct Session {
    pub(crate) map: Map,
    /// The calls of the frame wake.
    pub(crate) frame_wakes: Count,
    /// The token of the next frame that [`next_frame`](Self::next_frame)
    /// demands, above those that tests pick.
    next_token: AtomicU64,
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session").field("map", &self.map).finish_non_exhaustive()
    }
}

impl std::ops::Deref for Session {
    type Target = Map;

    fn deref(&self) -> &Map {
        &self.map
    }
}

impl Session {
    /// Attaches a render target to `map` as [`Map::attach_target`] does, whose
    /// frame wake counts its calls after it calls the one of `options`.
    pub(crate) fn attach(
        map: &Map,
        target: RenderTarget,
        mut options: AttachOptions,
    ) -> Result<(Session, ReplyWaiter<()>), Error> {
        let frame_wakes = Count::default();
        options.frame_wake = Some(frame_wakes.wake_after(options.frame_wake.take()));
        let (reply, attached) = ReplyWaiter::pair();
        map.attach_target(target, options, reply)?;
        Ok((Session { map: map.clone(), frame_wakes, next_token: AtomicU64::new(1 << 32) }, attached))
    }

    /// Waits until the session has `count` frame results, and takes them,
    /// and any that came with them.
    #[track_caller]
    pub(crate) fn take_results(&self, count: usize) -> Vec<FrameResult> {
        let mut results = Vec::new();
        until(&self.frame_wakes, || {
            results.extend(self.drain_frame_results().unwrap());
            results.len() >= count
        });
        results
    }

    /// Waits for the session's next frame result, and takes it, which must
    /// be the only one.
    #[track_caller]
    pub(crate) fn take_one(&self) -> FrameResult {
        let mut results = self.take_results(1);
        assert_eq!(1, results.len(), "{results:?}");
        results.swap_remove(0)
    }

    /// Demands a frame in `mode` with `token`, and waits for its result,
    /// taking the results before it.
    #[track_caller]
    pub(crate) fn frame(&self, mode: DemandMode, token: u64) -> FrameResult {
        self.demand_frame(FrameDemand::new(mode, token)).unwrap();
        let mut results = Vec::new();
        until(&self.frame_wakes, || {
            results.extend(self.drain_frame_results().unwrap());
            results.iter().any(|result| result.origin == DemandOrigin::Host(token))
        });
        results.into_iter().find(|result| result.origin == DemandOrigin::Host(token)).unwrap()
    }

    /// Demands a frame in `mode`, with a token of the session's own, and
    /// waits for its result.
    #[track_caller]
    pub(crate) fn next_frame(&self, mode: DemandMode) -> FrameResult {
        self.frame(mode, self.next_token.fetch_add(1, Ordering::Relaxed))
    }

    /// Demands frames until `done` takes the result of one: the first forced,
    /// then one for each update of the map.
    #[cfg(any(has_native_webgpu, has_vulkan, target_os = "linux", target_os = "android"))]
    #[track_caller]
    pub(crate) fn frames_until<T>(&self, mut done: impl FnMut(FrameResult) -> Option<T>) -> T {
        let mut mode = DemandMode::Force;
        loop {
            if let Some(value) = done(self.next_frame(mode)) {
                return value;
            }
            mode = DemandMode::WaitForUpdate;
        }
    }
}

/// The events that a runtime's handler received.
#[derive(Clone, Default)]
pub(crate) struct EventLog {
    shared: Arc<(Mutex<Vec<RuntimeEvent>>, Condvar)>,
}

impl EventLog {
    /// Sets the runtime's handler to one that records into the log.
    pub(crate) fn install(runtime: &Runtime) -> EventLog {
        let log = EventLog::default();
        let recorder = log.clone();
        wait(|r| runtime.set_event_handler(move |events| recorder.push(events), r));
        log
    }

    pub(crate) fn push(&self, events: &[RuntimeEvent]) {
        let (events_so_far, changed) = &*self.shared;
        events_so_far.lock().extend_from_slice(events);
        changed.notify_all();
    }

    pub(crate) fn events(&self) -> Vec<RuntimeEvent> {
        self.shared.0.lock().clone()
    }

    /// Waits until the events hold an event that `wanted` accepts, and
    /// returns it.
    pub(crate) fn wait_for(&self, mut wanted: impl FnMut(&RuntimeEvent) -> bool) -> RuntimeEvent {
        let mut found = None;
        self.wait_until(|events| {
            found = events.iter().find(|event| wanted(event)).cloned();
            found.is_some()
        });
        found.unwrap()
    }

    /// Waits until `done` holds for the events so far.
    pub(crate) fn wait_until(&self, mut done: impl FnMut(&[RuntimeEvent]) -> bool) {
        let (events, changed) = &*self.shared;
        let mut events = events.lock();
        while !done(&events) {
            changed.wait(&mut events);
        }
    }
}

/// A directory that is deleted when it drops.
pub(crate) struct TempDir(PathBuf);

impl TempDir {
    pub(crate) fn new() -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("mln-runtime-test-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }

    pub(crate) fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Loads the system's EGL library, or `MLN_EGL_LIBRARY` / `libEGL.dylib` on
/// macOS. Returns `None` when `MLN_RENDER_BACKEND` selects another backend.
#[cfg(all(has_gl_device, unix))]
#[expect(unsafe_code, reason = "loading EGL through khronos-egl is FFI")]
pub(crate) fn load_egl() -> Option<khronos_egl::DynamicInstance<khronos_egl::EGL1_4>> {
    type Egl = khronos_egl::DynamicInstance<khronos_egl::EGL1_4>;
    if !backend_selected(BackendType::OpenGL) {
        return None;
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(path) = std::env::var_os("MLN_EGL_LIBRARY").filter(|path| !path.is_empty()) {
            // SAFETY: loading the caller-named EGL library.
            return unsafe { Egl::load_required_from_filename(&path) }.ok();
        }
        // SAFETY: loading ANGLE's `libEGL.dylib`.
        unsafe { Egl::load_required_from_filename("libEGL.dylib") }.ok()
    }
    #[cfg(not(target_os = "macos"))]
    {
        // SAFETY: loading the system's EGL.
        unsafe { Egl::load_required() }.ok()
    }
}

/// Opens the test host's EGL display: ANGLE Metal on macOS, Mesa's
/// surfaceless platform elsewhere, falling back to the default display.
#[cfg(all(feature = "gl", any(target_os = "linux", target_os = "macos")))]
#[expect(unsafe_code, reason = "opening an EGL platform display is FFI")]
pub(crate) fn open_egl_display(
    egl: &khronos_egl::DynamicInstance<khronos_egl::EGL1_4>,
) -> Option<khronos_egl::Display> {
    use khronos_egl as egl;

    // SAFETY: the default native display is valid on every platform.
    unsafe {
        let platform_display = match egl.upcast::<egl::EGL1_5>() {
            #[cfg(target_os = "macos")]
            Some(egl15) => {
                const PLATFORM_ANGLE_ANGLE: egl::Enum = 0x3202;
                const PLATFORM_ANGLE_TYPE_ANGLE: egl::Attrib = 0x3203;
                const PLATFORM_ANGLE_TYPE_METAL_ANGLE: egl::Attrib = 0x3489;
                const PLATFORM_ANGLE_DEVICE_TYPE_ANGLE: egl::Attrib = 0x3209;
                const PLATFORM_ANGLE_DEVICE_TYPE_HARDWARE_ANGLE: egl::Attrib = 0x320A;
                egl15
                    .get_platform_display(
                        PLATFORM_ANGLE_ANGLE,
                        egl::DEFAULT_DISPLAY,
                        &[
                            PLATFORM_ANGLE_TYPE_ANGLE,
                            PLATFORM_ANGLE_TYPE_METAL_ANGLE,
                            PLATFORM_ANGLE_DEVICE_TYPE_ANGLE,
                            PLATFORM_ANGLE_DEVICE_TYPE_HARDWARE_ANGLE,
                            egl::ATTRIB_NONE,
                        ],
                    )
                    .ok()
            }
            #[cfg(not(target_os = "macos"))]
            Some(egl15) => {
                const PLATFORM_SURFACELESS_MESA: egl::Enum = 0x31DD;
                egl15.get_platform_display(PLATFORM_SURFACELESS_MESA, egl::DEFAULT_DISPLAY, &[egl::ATTRIB_NONE]).ok()
            }
            None => None,
        };
        platform_display.or_else(|| egl.get_display(egl::DEFAULT_DISPLAY))
    }
}
