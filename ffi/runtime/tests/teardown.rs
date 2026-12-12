// Dropping a runtime or a render session waits for the threads that it owns
// to end, and a drop on one of the library's threads doesn't wait there.

#![expect(clippy::disallowed_types, reason = "single-threaded test harness")]

use std::cell::RefCell;
use std::sync::mpsc::{Sender, channel};

use httpmock::MockServer;
use mln_engine::storage::resource_transform::Transformed;
use mln_runtime::{AttachOptions, Map, Reply, ResourceRequest, Runtime, RuntimeOptions};
use mln_style::size::Size;
use parking_lot::Mutex;

use crate::support::{Count, EMPTY_STYLE, map, offscreen, start, wait};

/// The calling thread's name, and a flag that it sets once it has ended.
#[derive(Clone)]
struct Ended {
    thread: String,
    /// Counts one once the thread has ended.
    flag: Count,
}

impl Ended {
    fn here() -> Ended {
        /// Sets its flag as the thread's locals are destroyed, which is
        /// after the thread's work and before a join of it returns.
        struct SetOnDrop(Ended);
        impl Drop for SetOnDrop {
            fn drop(&mut self) {
                self.0.flag.add();
            }
        }
        thread_local! {
            static ENDED: RefCell<Option<SetOnDrop>> = const { RefCell::new(None) };
        }
        ENDED.with(|ended| {
            let mut ended = ended.borrow_mut();
            let thread = std::thread::current().name().unwrap_or("unnamed").to_owned();
            ended.get_or_insert_with(|| SetOnDrop(Ended { thread, flag: Count::default() })).0.clone()
        })
    }

    fn has(&self) -> bool {
        self.flag.get() > 0
    }

    /// Waits until the thread has ended.
    fn wait(&self) {
        self.flag.wait_for(1);
    }
}

/// The runtime's thread.
fn runtime_thread(map: &Map) -> Ended {
    wait(|r| map.with_core(|_| Ended::here(), r))
}

/// Attaches an offscreen target whose frame wake increments `dropped` when
/// retired during teardown.
fn attach_tracking_wake(map: &Map, dropped: Count) {
    struct SignalOnDrop(Count);
    impl Drop for SignalOnDrop {
        fn drop(&mut self) {
            self.0.add();
        }
    }
    let guard = SignalOnDrop(dropped);
    let target = offscreen(Size::new(64, 64));
    let options = AttachOptions {
        frame_wake: Some(std::sync::Arc::new(move || {
            let _ = &guard;
        })),
        ..AttachOptions::default()
    };
    wait(|r| map.attach_target(target, options, r));
}

#[test]
fn dropping_a_runtime_waits_for_its_threads() {
    let server = MockServer::start();
    server.mock(|when, then| {
        when.method("GET").path("/style.json");
        then.status(200).body(EMPTY_STYLE);
    });
    let runtime = Runtime::new(&crate::support::online_options()).unwrap();
    // The resource transform runs on the thread of the runtime's network
    // file source.
    let (network, network_thread) = channel();
    let network = Mutex::new(network);
    wait(|r| {
        runtime.set_resource_transform(
            move |_, _, done| {
                let _ = network.lock().send(Ended::here());
                done(Ok(Transformed::default()));
            },
            r,
        )
    });
    let map = map(&runtime);
    wait(|r| map.set_style_url(format!("{}/style.json", server.base_url()), r));
    let threads = [runtime_thread(&map), network_thread.recv().unwrap()];
    drop(map);
    drop(runtime);
    for ended in threads {
        assert!(ended.has(), "the runtime's {} thread runs", ended.thread);
    }
}

#[test]
fn dropping_a_runtime_waits_for_its_network_thread_that_a_request_holds() {
    let server = MockServer::start();
    server.mock(|when, then| {
        when.method("GET").path("/style.json");
        then.status(200).body(EMPTY_STYLE);
    });
    let runtime = Runtime::new(&crate::support::online_options()).unwrap();
    let (network, network_thread) = channel();
    let network = Mutex::new(network);
    wait(|r| {
        runtime.set_resource_transform(
            move |_, _, done| {
                let _ = network.lock().send(Ended::here());
                done(Ok(Transformed::default()));
            },
            r,
        )
    });
    // The provider passes the first style through, to the network, and
    // hands the request for the second to this thread, which holds it, and
    // the network file source with it, past the runtime's drop.
    let (held, requests) = channel();
    wait(|r| {
        runtime.set_resource_provider(
            move |request: ResourceRequest| {
                if request.resource().url.starts_with("custom://") {
                    held.send(request).unwrap();
                } else {
                    request.pass_through().unwrap();
                }
            },
            r,
        )
    });
    let map = map(&runtime);
    wait(|r| map.set_style_url(format!("{}/style.json", server.base_url()), r));
    let network = network_thread.recv().unwrap();
    map.set_style_url("custom://held", Reply::ignore()).unwrap();
    let request = requests.recv().unwrap();
    drop(map);
    drop(runtime);
    assert!(network.has(), "the runtime's {} thread runs", network.thread);
    drop(request);
}

#[test]
fn dropping_a_map_waits_for_its_render_target_teardown() {
    let runtime = Runtime::new(&RuntimeOptions::default()).unwrap();
    let map = map(&runtime);
    let torn_down = Count::default();
    attach_tracking_wake(&map, torn_down.clone());
    wait(|r| map.detach_target(r));
    assert_eq!(torn_down.get(), 1, "the target hadn't finished tearing down before detach completed");
    // The map claim is already released, so another target can attach at once.
    let torn_down = Count::default();
    attach_tracking_wake(&map, torn_down.clone());
    drop(map);
    assert_eq!(torn_down.get(), 1, "the target hadn't finished tearing down before drop returned");
}

#[test]
fn a_runtime_dropped_on_its_own_thread_ends() {
    let runtime = Runtime::new(&RuntimeOptions::default()).unwrap();
    let map = map(&runtime);
    let ended = runtime_thread(&map);
    drop(runtime);
    // The runtime's thread waits until this thread has let go of the map,
    // then drops the map's last handle, and the runtime's with it.
    let (open, gate) = channel::<()>();
    map.with_core(move |_| gate.recv().unwrap(), Reply::ignore()).unwrap();
    let last = map.clone();
    map.with_core(move |_| drop(last), Reply::ignore()).unwrap();
    drop(map);
    open.send(()).unwrap();
    ended.wait();
}

#[test]
fn a_map_dropped_in_its_target_callback_ends() {
    let runtime = Runtime::new(&RuntimeOptions::default()).unwrap();
    let map = map(&runtime);
    let torn_down = Count::default();
    attach_tracking_wake(&map, torn_down.clone());
    // The runtime's thread waits in a callback until this thread has let go
    // of the map, then drops its last handle in the next one without
    // deadlocking on itself.
    let (open, gate) = channel::<()>();
    map.render_barrier(Reply::callback(move |_| gate.recv().unwrap())).unwrap();
    let last = map.clone();
    map.render_barrier(Reply::callback(move |_| drop(last))).unwrap();
    drop(map);
    open.send(()).unwrap();
    torn_down.wait_for(1);
}

#[test]
fn dropping_a_released_runtime_doesnt_wait_for_its_thread() {
    /// Waits as it drops, on the runtime's thread, for this thread to go on
    /// past the drop of the runtime, then says so. A drop of the runtime that
    /// waited for its thread would wait for ever.
    struct WaitsForHost(Mutex<std::sync::mpsc::Receiver<()>>, Sender<()>);
    impl Drop for WaitsForHost {
        fn drop(&mut self) {
            if self.0.get_mut().recv().is_ok() {
                let _ = self.1.send(());
            }
        }
    }
    let runtime = Runtime::new(&RuntimeOptions::default()).unwrap();
    let (go_on, gone_on) = channel();
    let (saw, saw_host) = channel();
    let blocker = WaitsForHost(Mutex::new(gone_on), saw);
    wait(|r| {
        runtime.set_event_handler(
            move |_| {
                let _ = &blocker;
            },
            r,
        )
    });
    let released = start(|r| runtime.release(r));
    drop(runtime);
    go_on.send(()).unwrap();
    saw_host.recv().expect("the runtime's thread saw this one go on");
    released.wait().unwrap();
}

#[test]
fn orderly_release_retires_session_wakes_before_completion() {
    let runtime = Runtime::new(&RuntimeOptions::default()).unwrap();
    let map = map(&runtime);

    // Detaching a target retires its wakes before completion, even when the
    // caller still holds the Map handle.
    let wake_dropped = Count::default();
    attach_tracking_wake(&map, wake_dropped.clone());
    wait(|r| map.detach_target(r));
    assert_eq!(wake_dropped.get(), 1, "the target's wake outlived its detach");

    // Releasing the map with an attached target retires its wakes before
    // completion and completes cleanly before runtime release.
    let wake_dropped = Count::default();
    attach_tracking_wake(&map, wake_dropped.clone());
    wait(|r| map.release(r));
    assert_eq!(wake_dropped.get(), 1, "the target's wake outlived map release");

    wait(|r| runtime.release(r));
}
