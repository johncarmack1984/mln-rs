//! The browser build: what a wasm instance needs to run mln-rs in a
//! browser, on the model of examples/web: wasm32-unknown-unknown without
//! atomics, one instance per Web Worker, each with its own memory and one
//! thread.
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

mod canvas_shaper;
mod frames;
mod math;
pub mod pump;
pub mod shaper;
pub mod tile_worker;
pub mod tile_workers;

use std::sync::Arc;

pub use tile_workers::{WebWorkerPlugin, WebWorkerRegistryPlan, WebWorkerRegistryStep};
use wasm_bindgen::prelude::*;

use crate::Registry;
use crate::exec::queue::Queue;
use crate::storage::OnlineFileSource;
use crate::storage::network_status::NetworkStatus;
use crate::worker::worker_codec::RemoteWorkers;

#[wasm_bindgen(module = "/src/web/web_glue.js")]
extern "C" {
    #[wasm_bindgen(js_name = settlePromise)]
    fn settle_promise_js(promise: &js_sys::Promise, cb: &JsValue) -> js_sys::Promise;

    #[wasm_bindgen(js_name = decodeBitmap)]
    pub(crate) fn decode_bitmap_js(bytes: &js_sys::Uint8Array, premultiply: bool) -> js_sys::Promise;

    #[wasm_bindgen(js_name = decodeStraight)]
    pub(crate) fn decode_straight_js(bytes: &js_sys::Uint8Array) -> js_sys::Promise;

    #[cfg(feature = "pmtiles")]
    #[wasm_bindgen(js_name = decompressBytes)]
    pub(crate) fn decompress_bytes_js(bytes: &js_sys::Uint8Array, format: &str) -> js_sys::Promise;

    #[wasm_bindgen(js_name = startFetch)]
    pub(crate) fn start_fetch_js(
        url: &str,
        range: Option<&str>,
        accept: Option<&str>,
        extra_headers: &js_sys::Array,
        preload: Option<&js_sys::Function>,
        revalidate: bool,
        has_range: bool,
    ) -> js_sys::Array;

    #[wasm_bindgen(js_name = abortFetch)]
    pub(crate) fn abort_fetch_js(controller: &JsValue);
}

/// Non-generic inner helper so `Closure::once_into_js` is monomorphized once.
fn settle_promise_boxed(
    promise: &js_sys::Promise,
    on_settled: Box<dyn FnOnce(Result<JsValue, JsValue>)>,
) -> js_sys::Promise {
    let cb = Closure::once_into_js(move |ok: bool, val: JsValue| {
        on_settled(if ok { Ok(val) } else { Err(val) });
    });
    settle_promise_js(promise, &cb)
}

/// Runs `on_settled` once `promise` resolves (`Ok`) or rejects (`Err`),
/// freeing its closure deterministically on either path.
#[doc(hidden)]
pub fn settle_promise(promise: &js_sys::Promise, on_settled: impl FnOnce(Result<JsValue, JsValue>) + 'static) {
    let _ = settle_promise_boxed(promise, Box::new(on_settled));
}

/// Like [`settle_promise`], returning the chained `Promise` that resolves once
/// `on_settled` has run.
pub(crate) fn settle_promise_chained(
    promise: &js_sys::Promise,
    on_settled: impl FnOnce(Result<JsValue, JsValue>) + 'static,
) -> js_sys::Promise {
    settle_promise_boxed(promise, Box::new(on_settled))
}

#[cfg(has_webgl)]
struct PromiseState {
    result: std::cell::Cell<Option<Result<JsValue, JsValue>>>,
    waker: std::cell::Cell<Option<std::task::Waker>>,
}

/// Minimal `Future` over a `js_sys::Promise` backed by [`settle_promise`].
#[cfg(has_webgl)]
pub(crate) struct PromiseFuture {
    state: std::rc::Rc<PromiseState>,
}

#[cfg(has_webgl)]
pub(crate) fn promise_future(promise: &js_sys::Promise) -> PromiseFuture {
    let state =
        std::rc::Rc::new(PromiseState { result: std::cell::Cell::new(None), waker: std::cell::Cell::new(None) });
    let weak = std::rc::Rc::downgrade(&state);
    settle_promise(promise, move |outcome| {
        if let Some(state) = weak.upgrade() {
            state.result.set(Some(outcome));
            if let Some(waker) = state.waker.take() {
                waker.wake();
            }
        }
    });
    PromiseFuture { state }
}

#[cfg(has_webgl)]
impl Future for PromiseFuture {
    type Output = Result<JsValue, JsValue>;

    fn poll(self: std::pin::Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> std::task::Poll<Self::Output> {
        if let Some(result) = self.state.result.take() {
            std::task::Poll::Ready(result)
        } else {
            self.state.waker.set(Some(cx.waker().clone()));
            std::task::Poll::Pending
        }
    }
}

/// Logs a panic's message to the console, and leaves it in the global
/// `mlnPanic`, for the JavaScript that runs the instance: wasm32-unknown-unknown
/// aborts on a panic, which traps the instance, and nothing may call into it
/// after that.
#[cfg_attr(feature = "web-exports", wasm_bindgen(js_name = mlnWebSetPanicHook))]
pub fn set_panic_hook() {
    std::panic::set_hook(Box::new(|info| {
        let message = JsValue::from_str(&info.to_string());
        web_sys::console::error_1(&message);
        let _ = js_sys::Reflect::set(&js_sys::global(), &JsValue::from_str("mlnPanic"), &message);
    }));
}

/// Asks the pump for a slice once `queue`'s earliest timed task is due.
#[doc(hidden)]
pub fn wake_for_timed<S>(queue: &Queue<S>) {
    if let Some(deadline) = queue.next_deadline() {
        pump::wake_at(deadline);
    }
}

/// The browser's own network loading, which looks for the host's responses
/// fetched ahead with `fetch_preloads` first. Its core's queue runs in the
/// pump's slices until the source drops, and in a slice of its own once a
/// retry or revalidation is due.
#[doc(hidden)]
#[must_use]
pub fn online(network: Arc<NetworkStatus>, fetch_preloads: Option<js_sys::Function>) -> OnlineFileSource {
    let (online, queue, mut core) = OnlineFileSource::local(network);
    core.set_fetch_preloads(fetch_preloads);
    queue.set_waker(Some(pump::waker()));
    let mut core = Some(core);
    pump::add_timed(move |deadline| {
        let Some(state) = &mut core else { return false };
        pump::run_queue(&queue, state, deadline);
        let stopped = queue.is_stopped() && !queue.has_pending();
        if stopped {
            queue.close();
            drop(core.take());
        } else {
            wake_for_timed(&queue);
        }
        !stopped
    })
    .detach();
    online
}

/// Tile workers for a renderer, in the instance's tile worker Web Workers,
/// whose jobs name `registry`'s registrations, or `None` where none start,
/// which leaves the tiles' jobs on the runtime's pool, in the pump's slices.
/// A Web Worker that panics is replaced by a new one.
#[doc(hidden)]
#[must_use]
pub fn tile_workers(registry: &Arc<Registry>, plugins: &tile_workers::WebPluginsHandle) -> Option<RemoteWorkers> {
    let steps = match plugins.get() {
        tile_workers::StoredWebRegistryPlan::DefaultBuiltins => None,
        tile_workers::StoredWebRegistryPlan::ReplaySteps(steps) => Some(steps),
        tile_workers::StoredWebRegistryPlan::LocalOnly => {
            return None;
        }
    };
    tile_workers::connect_workers(Arc::clone(registry), steps).ok()
}
