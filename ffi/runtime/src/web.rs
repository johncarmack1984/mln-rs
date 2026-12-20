//! The browser build: what a wasm instance needs to run mln-rs in a
//! browser, on the model of examples/web: wasm32-unknown-unknown without
//! atomics, one instance per Web Worker, each with its own memory and one
//! thread. Requires `OffscreenCanvas` (Safari 16.4+, Chromium, Firefox).
//!
//! - [`pump`]: the instance's work on its own event loop. Its queues and
//!   pools wake it, and it runs them in slices of a few milliseconds, each a
//!   task of its own, so that input, worker replies and animation frames
//!   get in between.
//! - [`tile_workers`]: the map side of tile workers in other Web Workers,
//!   for `mln_engine`'s `RemoteWorkers`, multiplexed over `Worker.postMessage`.
//! - [`tile_worker`]: the side of a Web Worker that runs tile workers, one
//!   `TileWorkerHost` per session that a map opened. The app's module
//!   exports its entry point, so that the Web Worker lays out with the
//!   app's registrations.
//! - [`shaper`]: the font-face shaper as a second module, which the map's
//!   instance loads the first time a style declares font faces.
//!
//! The instance has no other threads, so a runtime's queue (which also runs
//! its core-worker render sessions), its pool, and its network loading run on
//! the thread that made them, in the slices of the instance's pump. Nothing
//! waits: a command runs in a later slice, never inside the call that sent it.
//! Each session's renderer runs its tiles' jobs in Web Workers of the
//! instance's own, and shapes font faces with the shaper module (the runtime's
//! font-face engine) once a style declares them.

pub use mln_engine::web::{
    WebWorkerPlugin, WebWorkerRegistryPlan, WebWorkerRegistryStep, pump, set_panic_hook, shaper, tile_worker,
    tile_workers,
};
use mln_style::hash::HashMap;

use crate::runtime::{CoreQueue, CoreState};

/// Runs a runtime's `queue` with its `core` in the pump's slices until the
/// queue stops. The runtime's context registers its local pool with the pump
/// and tears it down when `core` drops.
pub(crate) fn drive(queue: CoreQueue, mut core: CoreState) {
    queue.set_waker(Some(pump::waker()));
    pump::add_timed(move |deadline| {
        pump::run_queue(&queue, &mut core, deadline);
        let stopped = queue.is_stopped() && !queue.has_pending();
        if stopped {
            queue.close();
            core = CoreState::Stopped;
        } else {
            mln_engine::web::wake_for_timed(&queue);
        }
        !stopped
    })
    .detach();
}

/// `!Send` JS canvases in transit to a session's worker on this thread.
#[derive(Default)]
struct Canvases {
    entries: HashMap<u64, wasm_bindgen::JsValue>,
    next_key: u64,
}

thread_local! {
    #[expect(clippy::disallowed_types, reason = "thread-local !Send browser canvas table on single-threaded wasm32")]
    static CANVASES: std::cell::RefCell<Canvases> = std::cell::RefCell::default();
}

fn with_canvases<R>(f: impl FnOnce(&mut Canvases) -> R) -> Option<R> {
    CANVASES.try_with(|canvases| f(&mut canvases.borrow_mut())).ok()
}

/// A canvas handed to a session's worker: its key in the thread-local table,
/// where it waits on this thread until the worker [`take`](Self::take)s it
/// or this drops.
pub(crate) struct HandedCanvas {
    key: u64,
}

/// Hands `canvas` across a `Send` queue boundary on this thread.
pub(crate) fn hand_canvas(canvas: wasm_bindgen::JsValue) -> HandedCanvas {
    let key = with_canvases(|canvases| {
        let key = canvases.next_key;
        canvases.next_key += 1;
        canvases.entries.insert(key, canvas);
        key
    });
    HandedCanvas { key: key.unwrap_or(u64::MAX) }
}

impl HandedCanvas {
    /// The canvas, unless this thread is ending.
    pub(crate) fn take(self) -> Option<wasm_bindgen::JsValue> {
        self.remove()
    }

    /// The canvas, which stays handed, unless this thread is ending.
    #[cfg(has_webgl)]
    pub(crate) fn get(&self) -> Option<wasm_bindgen::JsValue> {
        with_canvases(|canvases| canvases.entries.get(&self.key).cloned()).flatten()
    }

    fn remove(&self) -> Option<wasm_bindgen::JsValue> {
        with_canvases(|canvases| canvases.entries.remove(&self.key)).flatten()
    }
}

impl Drop for HandedCanvas {
    fn drop(&mut self) {
        drop(self.remove());
    }
}
