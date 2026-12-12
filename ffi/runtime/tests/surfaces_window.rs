// Surface sessions that present to X11 windows: the frames they render,
// releasing the surface, and moving to another window. It needs an X server
// that the GPU can present to, so it is ignored by default: run
// `cargo test -p mln-rs-runtime --test integration surfaces_window:: -- --ignored` in a
// desktop session, or in a headless compositor such as
// `kwin_wayland --virtual --xwayland --exit-with-session <script>`. Xvfb has
// no DRI3, which Mesa's Vulkan drivers need to present.

#![cfg(target_os = "linux")]

use std::sync::Arc;

use mln_runtime::{
    AttachOptions, DemandMode, DemandOrigin, Driver, DriverWork, FrameDemand, FrameDisposition, FrameResult, Map,
    RenderTarget, Reply, Runtime, Surface,
};
use mln_style::size::Size;
use winit::dpi::PhysicalSize;
use winit::event_loop::EventLoop;
use winit::platform::x11::EventLoopBuilderExtX11;
use winit::window::Window;

use crate::support::{Count, runtime, until, wait};

const STYLE: &str =
    r##"{"version":8,"sources":{},"layers":[{"id":"bg","type":"background","paint":{"background-color":"#00ff00"}}]}"##;

fn map(runtime: &Runtime) -> Map {
    let map = crate::support::map(runtime);
    wait(|r| map.set_style_json(STYLE, r));
    map
}

fn waking_reply<T: Send + 'static>(
    wakes: &Count,
) -> (Reply<T>, std::sync::mpsc::Receiver<Result<T, mln_runtime::Error>>) {
    let (sender, receiver) = std::sync::mpsc::channel();
    let wakes = wakes.clone();
    let reply = Reply::callback(move |result| {
        let _ = sender.send(result);
        wakes.add();
    });
    (reply, receiver)
}

/// A session, its driver work when the host drives it, and a count of its
/// frame and driver work wakes and of the completions that the test waits
/// for, which the test waits on.
struct Presenting {
    map: Map,
    driver: Option<DriverWork>,
    wakes: Count,
}

impl Presenting {
    /// Waits until `done` holds, servicing the session meanwhile when the
    /// host drives it.
    fn until(&self, mut done: impl FnMut() -> bool) {
        until(&self.wakes, || {
            if let Some(driver) = &self.driver {
                driver.service().unwrap();
            }
            done()
        });
    }

    /// Demands a forced frame, and takes its result.
    fn frame(&self, token: u64) -> FrameResult {
        self.map.demand_frame(FrameDemand::new(DemandMode::Force, token)).unwrap();
        let mut results = Vec::new();
        self.until(|| {
            results.extend(self.map.drain_frame_results().unwrap());
            !results.is_empty()
        });
        assert_eq!(1, results.len(), "{results:?}");
        assert_eq!(DemandOrigin::Host(token), results[0].origin);
        results.swap_remove(0)
    }

    /// Waits for a reply made with [`waking_reply`] on `self.wakes`.
    fn wait_reply<T: Send + 'static>(&self, receiver: &std::sync::mpsc::Receiver<Result<T, mln_runtime::Error>>) -> T {
        let mut result = None;
        self.until(|| {
            result = result.take().or_else(|| receiver.try_recv().ok());
            result.is_some()
        });
        result.unwrap().unwrap()
    }

    /// Sends a command and waits for its reply, servicing the driver meanwhile.
    fn done<T: Send + 'static>(&self, send: impl FnOnce(Reply<T>) -> Result<(), mln_runtime::Error>) -> T {
        let (reply, receiver) = waking_reply(&self.wakes);
        send(reply).unwrap();
        self.wait_reply(&receiver)
    }
}

/// Renders to `first`, releases the surface, then moves to `second`.
fn present(map: &Map, driver_kind: Driver, first: &Arc<Window>, second: &Arc<Window>) {
    let target =
        RenderTarget::Surface { size: Size::new(64, 48), surface: Surface::window(Arc::clone(first)), device: None };
    let wakes = Count::default();
    let options = AttachOptions {
        driver: driver_kind,
        frame_wake: Some(wakes.wake()),
        driver_work_wake: Some(wakes.wake()),
        ..Default::default()
    };
    let (reply, attached) = waking_reply(&wakes);
    map.attach_target(target, options, reply).unwrap();
    let driver = (driver_kind == Driver::CallerThread).then(|| map.take_driver_work().unwrap());
    let host = Presenting { map: map.clone(), driver, wakes };
    host.wait_reply(&attached);
    assert!(map.render_capabilities().unwrap().presentation);
    assert!(map.render_snapshot().unwrap().unwrap().has_target);

    let shown = host.frame(1);
    assert_eq!(FrameDisposition::Rendered, shown.disposition);
    assert_eq!(Size::new(64, 48), shown.view.unwrap().extent.size);

    host.done(|r| map.release_target(r));
    assert!(!map.render_snapshot().unwrap().unwrap().has_target);
    assert_eq!(FrameDisposition::TargetNotReady, host.frame(2).disposition);

    host.done(|r| map.set_surface(Size::new(80, 40), Surface::window(Arc::clone(second)), r));
    let snapshot = map.render_snapshot().unwrap().unwrap();
    assert!(snapshot.has_target);
    assert_eq!(Size::new(80, 40), snapshot.extent.size);
    let moved = host.frame(3);
    assert_eq!(FrameDisposition::Rendered, moved.disposition);
    assert_eq!(Size::new(80, 40), moved.view.unwrap().extent.size);

    host.done(|r| map.detach_target(r));
}

#[test]
#[ignore = "needs an X server"]
fn surface_sessions_present_release_and_move_between_windows() {
    let event_loop = EventLoop::builder().with_x11().with_any_thread(true).build().unwrap();
    let window = |width, height| {
        #[expect(deprecated, reason = "the test runs no event loop to create windows from")]
        let window = event_loop
            .create_window(Window::default_attributes().with_inner_size(PhysicalSize::new(width, height)))
            .unwrap();
        Arc::new(window)
    };
    let first = window(64, 48);
    let second = window(80, 40);
    let runtime = runtime();
    let map = map(&runtime);
    present(&map, Driver::CoreWorker, &first, &second);
    present(&map, Driver::CallerThread, &first, &second);
}
