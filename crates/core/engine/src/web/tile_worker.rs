//! The side of a Web Worker that runs tile workers: its own wasm instance,
//! with its own memory, and a `TileWorkerHost` for each map session that
//! connected to it ([`tile_workers`](super::tile_workers) describes the
//! messages). Sessions multiplex over `Worker.postMessage` by session id — no
//! transferred `MessagePort`s — so `WebKit` Networking process restarts cannot
//! close the channel.
//!
//! A host runs a tile's job as its message arrives, one job per message, so
//! the browser's event loop runs between jobs; raster and raster-dem tiles'
//! images decode in the browser's decoder, whose answer the job replies with
//! later. A raster tile's reply carries the decoded `ImageBitmap` itself,
//! transferred.
//!
//! The JavaScript that runs the Web Worker sends `{fatal: message}` instead
//! when the instance panics, which it sees as an `error` event: nothing may
//! call into the instance after that.

use std::rc::Rc;
use std::sync::Arc;

use mln_style::hash::HashMap;
use parking_lot::Mutex;
use wasm_bindgen::prelude::*;

use super::{frames, pump};
use crate::worker::job::JobId;
use crate::worker::worker_codec::{Encoded, TileWorkerHost, job_header};
use crate::{Registry, log_target};

/// The tile workers of one map session.
struct Session {
    id: u32,
    /// Dropped before the replies it sends to.
    host: TileWorkerHost,
    /// Keeps any plugin registrations and Wasm instances backing `host`'s
    /// registry alive until this session disconnects.
    _keep_alive: Option<Arc<dyn std::any::Any + Send + Sync>>,
    replies: Arc<Mutex<Vec<Encoded>>>,
    _step: pump::Step,
}

type PongState = (Arc<Mutex<Vec<u32>>>, pump::Step);

thread_local! {
    #[expect(clippy::disallowed_types, reason = "thread-local !Send worker sessions on single-threaded wasm32")]
    static SESSIONS: std::cell::RefCell<HashMap<u32, Rc<Session>>> = std::cell::RefCell::default();
    #[expect(clippy::disallowed_types, reason = "thread-local !Send worker pong queue on single-threaded wasm32")]
    static PONGS: std::cell::RefCell<Option<PongState>> = const { std::cell::RefCell::new(None) };
}

/// Extracts a positive `u32` JS number.
pub(super) fn js_u32(value: &JsValue) -> Option<u32> {
    let number = value.as_f64()?;
    (number.is_finite() && number >= 1.0 && number <= f64::from(u32::MAX) && number.fract() == 0.0)
        .then_some(number as u32)
}

fn worker_scope() -> Option<web_sys::DedicatedWorkerGlobalScope> {
    js_sys::global().dyn_into::<web_sys::DedicatedWorkerGlobalScope>().ok()
}

/// Runs tile workers for map session `session`, until it disconnects, laying
/// out with `registry`, which must be filled by the same calls as the map
/// side's: a job that names a registration it lacks fails. The app's module
/// exports it as `mlnWebServeTileWorker`, which the Web Worker's script calls
/// after the module's `init`.
pub fn serve(session: u32, registry: Arc<Registry>) {
    serve_with_keep_alive(session, registry, None);
}

/// Runs tile workers as [`serve`] does while holding `keep_alive` until the
/// session disconnects.
pub fn serve_with_keep_alive(
    session: u32,
    registry: Arc<Registry>,
    keep_alive: Option<Arc<dyn std::any::Any + Send + Sync>>,
) {
    serve_with_cache_bytes(session, registry, keep_alive, None);
}

/// Runs tile workers as [`serve_with_keep_alive`] does with an optional
/// per-session data cache budget in bytes. Defaults to 32 MiB.
pub fn serve_with_cache_bytes(
    session: u32,
    registry: Arc<Registry>,
    keep_alive: Option<Arc<dyn std::any::Any + Send + Sync>>,
    data_cache_bytes: Option<u32>,
) {
    // The Web Worker's script reports a panic's message from `mlnPanic`.
    super::set_panic_hook();
    let replies = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&replies);
    // A raster tile's reply comes once the browser decoded its image,
    // outside a slice.
    let send = move |reply| {
        sink.lock().push(reply);
        pump::wake();
    };
    let host = match data_cache_bytes {
        Some(bytes) => TileWorkerHost::with_cache_bytes(registry, bytes as usize, send),
        None => TileWorkerHost::new(registry, send),
    };
    let entry = Rc::new_cyclic(|weak: &std::rc::Weak<Session>| {
        let session_ref = std::rc::Weak::clone(weak);
        let step = pump::add(move || {
            if let Some(session) = session_ref.upgrade() {
                session.send_replies();
            }
            true
        });
        Session { id: session, host, _keep_alive: keep_alive, replies, _step: step }
    });
    SESSIONS.with(|sessions| {
        sessions.borrow_mut().insert(session, entry);
    });
}

/// Records the job currently executing on `self.mlnActiveJob` and clears it
/// when the job finishes normally. On a wasm32 trap/abort `Drop` does not run,
/// leaving `self.mlnActiveJob` intact for the worker's error handler to report
/// back to the map side.
struct ActiveJobGuard {
    active: bool,
}

impl ActiveJobGuard {
    fn set(session_id: u32, bytes: &[u8]) -> Self {
        let Some((id, header)) = job_header(bytes) else {
            return Self { active: false };
        };
        let entry = js_sys::Object::new();
        let _ = js_sys::Reflect::set(&entry, &JsValue::from_str("session"), &JsValue::from(session_id));
        let header = js_sys::Uint8Array::from(header);
        let _ = js_sys::Reflect::set(&entry, &JsValue::from_str("header"), &header);
        if let JobId::Tile { tile, .. } = id {
            let _ = js_sys::Reflect::set(&entry, &JsValue::from_str("tile"), &JsValue::from_str(&tile.id.to_string()));
        }
        let _ = js_sys::Reflect::set(&js_sys::global(), &JsValue::from_str("mlnActiveJob"), &entry);
        Self { active: true }
    }
}

impl Drop for ActiveJobGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = js_sys::Reflect::set(&js_sys::global(), &JsValue::from_str("mlnActiveJob"), &JsValue::UNDEFINED);
        }
    }
}

/// Handles a multiplexed session message (`[session, frame]` or
/// `[session, null]`) or liveness ping (`{ping: token}`) received on a tile
/// worker's `onmessage`.
#[cfg_attr(feature = "web-exports", wasm_bindgen(js_name = mlnWebTileWorkerMessage))]
pub fn on_message(data: &JsValue) {
    if let Some(pair) = data.dyn_ref::<js_sys::Array>()
        && pair.length() == 2
        && let Some(session_id) = js_u32(&pair.get(0))
    {
        let payload = pair.get(1);
        if payload.is_null() {
            SESSIONS.with(|sessions| {
                sessions.borrow_mut().remove(&session_id);
            });
            return;
        }
        let session = SESSIONS.with(|sessions| sessions.borrow().get(&session_id).cloned());
        let Some(session) = session else {
            frames::close_bitmaps(&payload);
            return;
        };
        // A malformed request gets the reply of a frame without a header: the
        // map side then takes this instance as lost.
        let request = frames::read(&payload, false).and_then(|mut frames| frames.pop()).unwrap_or_default();
        let _active = ActiveJobGuard::set(session_id, &request.bytes);
        session.host.handle(request);
        pump::wake();
        return;
    }
    if let Some(token) = js_sys::Reflect::get(data, &JsValue::from_str("ping")).ok().and_then(|v| js_u32(&v)) {
        queue_pong(token);
        return;
    }
    frames::close_bitmaps(data);
}

/// Replies to a `{ping: token}` on the next pump slice so a wedged pump fails
/// liveness checks too.
fn queue_pong(token: u32) {
    PONGS.with(|slot| {
        let mut slot = slot.borrow_mut();
        let (queue, _) = slot.get_or_insert_with(|| {
            let queue = Arc::new(Mutex::new(Vec::<u32>::new()));
            let drain = Arc::clone(&queue);
            let step = pump::add(move || {
                let tokens = std::mem::take(&mut *drain.lock());
                if !tokens.is_empty()
                    && let Some(scope) = worker_scope()
                {
                    for token in tokens {
                        let reply = js_sys::Object::new();
                        let _ = js_sys::Reflect::set(&reply, &JsValue::from_str("pong"), &JsValue::from(token));
                        let _ = scope.post_message(&reply);
                    }
                }
                true
            });
            (queue, step)
        });
        queue.lock().push(token);
    });
    pump::wake();
}

impl Session {
    /// Sends the replies since the last batch, their payloads transferred.
    fn send_replies(&self) {
        let replies = std::mem::take(&mut *self.replies.lock());
        if replies.is_empty() {
            return;
        }
        let Some(scope) = worker_scope() else {
            return;
        };
        let transfer = js_sys::Array::new();
        let batch: js_sys::Array = replies.into_iter().map(|reply| frames::write(reply, &transfer)).collect();
        let message = js_sys::Array::of2(&JsValue::from(self.id), &batch);
        if let Err(error) = frames::post_worker_global(&scope, &message, &transfer) {
            tracing::error!(target: log_target::GENERAL, error = ?error, "Posting tile worker replies failed");
            // The replies' jobs are lost: the map side gives them to another
            // instance once it reads that this one is.
            let lost = js_sys::Array::of2(&JsValue::from(self.id), &js_sys::Array::of1(&frames::lost()));
            let _ = scope.post_message(&lost);
        }
    }
}
