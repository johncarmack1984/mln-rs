//! The map side of tile workers in other Web Workers: `mln_engine`'s
//! `WorkerInstances` multiplexed directly over `Worker.postMessage` by session
//! id (no transferred `MessagePort`s), whose other end a Web Worker serves
//! with [`tile_worker::serve`](super::tile_worker::serve) and
//! [`tile_worker::on_message`](super::tile_worker::on_message).
//!
//! A request goes as `[session, frame]`, and a batch of replies comes back as
//! `[session, [frame, ...]]` (`frames`). A request's payloads are the tiles'
//! encoded data; a reply's are pixels, vertices and indices as `Uint8Array`s,
//! and raster tiles' images as the `ImageBitmap`s the browser decoded them
//! into. A Web Worker whose instance panicked sends `{fatal: message}` instead:
//! its jobs are lost, and a new Web Worker takes its place if the map side can
//! start one. So are they when a batch is malformed, or when a request can't
//! be posted.

use std::cell::Cell;
use std::rc::{Rc, Weak};
use std::sync::Arc;

use mln_style::hash::HashMap;
use parking_lot::Mutex;
use wasm_bindgen::prelude::*;

use super::{frames, tile_worker};
use crate::worker::job::JobId;
use crate::worker::worker_codec::{Encoded, RemoteWorkers, ReplySink, WorkerInstances, read_job_id, read_reply_header};
use crate::{Registry, log_target};

/// A standalone WebAssembly plugin to instantiate in each tile worker Web
/// Worker connected by a runtime.
#[derive(Clone, Debug, PartialEq)]
pub struct WebWorkerPlugin {
    /// The compiled `WebAssembly.Module` of the plugin.
    pub module: JsValue,
    /// The configuration bytes passed to the plugin's entry point.
    pub config: Vec<u8>,
}

/// One step of rebuilding a custom registry inside each tile worker Web Worker
/// in the same order the host builder executed.
#[derive(Clone, Debug, PartialEq)]
pub enum WebWorkerRegistryStep {
    /// Register the MapLibre Style Spec built-ins.
    Builtins,
    /// Allow experimental style syntax during worker layout.
    ExperimentalStyle,
    /// Load a standalone WebAssembly plugin module.
    Plugin(WebWorkerPlugin),
}

/// How tile workers reproduce a runtime's registry in the browser.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum WebWorkerRegistryPlan {
    /// Use the worker's default built-in registry.
    #[default]
    DefaultBuiltins,
    /// Replay the ordered registry setup steps.
    ReplaySteps(Vec<WebWorkerRegistryStep>),
    /// The registry contains in-process registrations (such as `ENTRY_POINT`
    /// plugins) that stock tile workers cannot replay; lay out tiles locally
    /// on this thread.
    LocalOnly,
}

#[derive(Clone)]
pub(super) enum StoredWebRegistryPlan {
    DefaultBuiltins,
    ReplaySteps(Rc<[WebWorkerRegistryStep]>),
    LocalOnly,
}

/// The tile-worker registry replay plans of live runtimes on this thread, by handle ID.
#[derive(Default)]
struct WebPluginsTable {
    next_id: u64,
    entries: HashMap<u64, StoredWebRegistryPlan>,
}

thread_local! {
    #[expect(clippy::disallowed_types, reason = "thread-local !Send Web Worker plugin table on single-threaded wasm32")]
    static WEB_PLUGINS: std::cell::RefCell<WebPluginsTable> = std::cell::RefCell::default();
}

/// Runs `f` with the plugin table, unless this thread is ending.
fn with_web_plugins<R>(f: impl FnOnce(&mut WebPluginsTable) -> R) -> Option<R> {
    WEB_PLUGINS.try_with(|table| f(&mut table.borrow_mut())).ok()
}

struct WebPluginsEntry {
    id: u64,
}

impl Drop for WebPluginsEntry {
    fn drop(&mut self) {
        let _ = with_web_plugins(|table| table.entries.remove(&self.id));
    }
}

/// A `Send + Sync` handle to a runtime's [`WebWorkerRegistryPlan`] stored on
/// this single-threaded wasm32 instance. `entry == None` represents
/// [`WebWorkerRegistryPlan::DefaultBuiltins`]. Dropping the last clone removes
/// its entry.
#[doc(hidden)]
#[derive(Clone, Default)]
pub struct WebPluginsHandle {
    entry: Option<Arc<WebPluginsEntry>>,
}

impl WebPluginsHandle {
    #[doc(hidden)]
    #[must_use]
    pub fn from_plan(plan: WebWorkerRegistryPlan) -> Self {
        let stored = match plan {
            WebWorkerRegistryPlan::DefaultBuiltins => return Self::default(),
            WebWorkerRegistryPlan::ReplaySteps(steps) => {
                if matches!(steps.as_slice(), [WebWorkerRegistryStep::Builtins]) {
                    return Self::default();
                }
                StoredWebRegistryPlan::ReplaySteps(steps.into())
            }
            WebWorkerRegistryPlan::LocalOnly => StoredWebRegistryPlan::LocalOnly,
        };
        let entry = with_web_plugins(|table| {
            let id = table.next_id;
            table.next_id += 1;
            table.entries.insert(id, stored);
            Arc::new(WebPluginsEntry { id })
        });
        Self { entry }
    }

    pub(super) fn get(&self) -> StoredWebRegistryPlan {
        let Some(entry) = self.entry.as_ref() else {
            return StoredWebRegistryPlan::DefaultBuiltins;
        };
        with_web_plugins(|table| table.entries.get(&entry.id).cloned())
            .flatten()
            .unwrap_or(StoredWebRegistryPlan::DefaultBuiltins)
    }
}

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_name = setTimeout)]
    fn set_timeout(handler: &js_sys::Function, delay: i32) -> JsValue;

    #[wasm_bindgen(js_name = clearTimeout)]
    fn clear_timeout(id: &JsValue);
}

const DEFAULT_PING_TIMEOUT_MS: u32 = 500;

fn get_prop(object: &JsValue, key: &str) -> Option<JsValue> {
    js_sys::Reflect::get(object, &JsValue::from_str(key)).ok().filter(|value| !value.is_undefined() && !value.is_null())
}

fn get_u32(object: &JsValue, key: &str) -> Option<u32> {
    let value = get_prop(object, key)?;
    tile_worker::js_u32(&value)
}

/// What a map's sessions deliver replies and fatal reports to.
struct Handlers {
    sink: ReplySink,
    on_fatal: Box<dyn Fn(usize, JsValue)>,
}

impl Handlers {
    /// Reports instance `instance` lost once for this session so its
    /// replacement isn't lost too.
    fn lose(&self, instance: usize, lost: &Cell<bool>) {
        if !lost.replace(true) {
            self.sink.lost(instance);
        }
    }

    /// Reports instance `instance` lost while executing `job`, once for this
    /// session.
    fn lose_on_job(&self, instance: usize, lost: &Cell<bool>, job: JobId, error: String) {
        if !lost.replace(true) {
            self.sink.lost_on_job(instance, job, error);
        }
    }
}

/// Decodes the optional `activeJob` metadata attached to a worker `{fatal}`
/// message (`{ session, header, tile? }`).
fn read_active_job(data: &JsValue) -> Option<(u32, JobId, Option<String>)> {
    let active = get_prop(data, "activeJob")?;
    let session_id = get_u32(&active, "session")?;
    let header = get_prop(&active, "header")?.dyn_into::<js_sys::Uint8Array>().ok()?;
    let mut bytes = vec![0u8; header.length() as usize];
    header.copy_to(&mut bytes);
    let (job_id, rest) = read_job_id(&bytes)?;
    if !rest.is_empty() {
        return None;
    }
    let tile = get_prop(&active, "tile").and_then(|value| value.as_string());
    Some((session_id, job_id, tile))
}

/// A Web Worker owned by a pool generation, demultiplexing replies, pings, and
/// fatal errors across every map session connected to it. Calls `terminate()`
/// when the last pool and map session referencing it drop.
struct WorkerHandle {
    worker: web_sys::Worker,
    sessions: Mutex<HashMap<u32, Weak<Session>>>,
    pending_pings: Mutex<HashMap<u32, js_sys::Function>>,
    next_ping_token: Cell<u32>,
    on_message: Closure<dyn FnMut(web_sys::MessageEvent)>,
}

impl WorkerHandle {
    fn new(worker: web_sys::Worker) -> Rc<WorkerHandle> {
        Rc::new_cyclic(|weak: &Weak<WorkerHandle>| {
            let weak_msg = Weak::clone(weak);
            let on_message = Closure::<dyn FnMut(web_sys::MessageEvent)>::new(move |event: web_sys::MessageEvent| {
                let Some(this) = weak_msg.upgrade() else { return };
                this.handle_message(&event.data());
            });
            let _ = worker.add_event_listener_with_callback("message", on_message.as_ref().unchecked_ref());
            WorkerHandle {
                worker,
                sessions: Mutex::new(HashMap::default()),
                pending_pings: Mutex::new(HashMap::default()),
                next_ping_token: Cell::new(0),
                on_message,
            }
        })
    }

    fn handle_message(&self, data: &JsValue) {
        if let Some(pair) = data.dyn_ref::<js_sys::Array>()
            && pair.length() == 2
            && let Some(session_id) = tile_worker::js_u32(&pair.get(0))
        {
            let batch = pair.get(1);
            let session = self.sessions.lock().get(&session_id).and_then(Weak::upgrade);
            let Some(session) = session else {
                frames::close_bitmaps(&batch);
                return;
            };
            let Some(replies) = frames::read(&batch, true) else {
                tracing::error!(
                    target: log_target::GENERAL,
                    instance = session.instance,
                    "A tile worker sent a malformed batch of replies"
                );
                session.lose();
                return;
            };
            for reply in replies {
                if read_reply_header(&reply.bytes).is_none() {
                    session.lose();
                    return;
                }
                session.handlers.sink.send(session.instance, reply);
            }
            return;
        }
        if let Some(token) = get_u32(data, "pong") {
            let resolve = self.pending_pings.lock().remove(&token);
            if let Some(resolve) = resolve {
                let _ = resolve.call1(&JsValue::UNDEFINED, &JsValue::TRUE);
            }
            return;
        }
        if let Some(message) = get_prop(data, "setupError") {
            if let Some(session_id) = get_u32(data, "session") {
                let session = self.sessions.lock().get(&session_id).and_then(Weak::upgrade);
                if let Some(session) = session {
                    session.allow_respawn.set(false);
                    (session.handlers.on_fatal)(session.instance, message);
                    session.lose();
                }
            }
            return;
        }
        if let Some(message) = get_prop(data, "fatal") {
            let active = read_active_job(data);
            let error_text = message.as_string().unwrap_or_else(|| format!("{message:?}"));
            for session in self.live_sessions() {
                if let Some((active_session, job_id, ref tile)) = active
                    && active_session == session.id
                {
                    let detail = match tile {
                        Some(tile) => format!("tile {tile}: {error_text}"),
                        None => error_text.clone(),
                    };
                    (session.handlers.on_fatal)(session.instance, JsValue::from_str(&detail));
                    session.lose_on_job(job_id, detail);
                } else {
                    (session.handlers.on_fatal)(session.instance, message.clone());
                    session.lose();
                }
            }
        }
    }

    fn live_sessions(&self) -> Vec<Rc<Session>> {
        let mut sessions = self.sessions.lock();
        let mut live = Vec::with_capacity(sessions.len());
        sessions.retain(|_, weak| match weak.upgrade() {
            Some(session) => {
                live.push(session);
                true
            }
            None => false,
        });
        live
    }

    fn has_live_sessions(&self) -> bool {
        !self.live_sessions().is_empty()
    }

    fn lose_all(&self) {
        for session in self.live_sessions() {
            session.lose();
        }
    }

    fn open_session(
        &self,
        session_id: u32,
        registry_steps: Option<&[WebWorkerRegistryStep]>,
        data_cache_bytes: u32,
    ) -> Result<(), String> {
        let message = js_sys::Object::new();
        let _ = js_sys::Reflect::set(&message, &JsValue::from_str("session"), &JsValue::from(session_id));
        let _ = js_sys::Reflect::set(&message, &JsValue::from_str("module"), &wasm_bindgen::module());
        let _ = js_sys::Reflect::set(&message, &JsValue::from_str("dataCacheBytes"), &JsValue::from(data_cache_bytes));
        if let Some(steps) = registry_steps {
            let _ = js_sys::Reflect::set(&message, &JsValue::from_str("registrySteps"), &registry_steps_array(steps));
        }
        self.worker.post_message(&message).map_err(|error| format!("posting to a tile worker failed: {error:?}"))
    }

    fn ping(self: &Rc<Self>, timeout_ms: i32) -> Ping {
        let token = self.next_ping_token.get().wrapping_add(1).max(1);
        self.next_ping_token.set(token);
        let mut resolver = None;
        let pong = js_sys::Promise::new(&mut |resolve, _| {
            resolver = Some(resolve);
        });
        if let Some(resolve) = resolver {
            self.pending_pings.lock().insert(token, resolve);
        }
        let message = js_sys::Object::new();
        let _ = js_sys::Reflect::set(&message, &JsValue::from_str("ping"), &JsValue::from(token));
        if self.worker.post_message(&message).is_err() {
            self.pending_pings.lock().remove(&token);
            return Ping::Immediate(false);
        }
        let mut timer_id = JsValue::UNDEFINED;
        let timeout = js_sys::Promise::new(&mut |resolve, _| {
            timer_id = set_timeout(&resolve, timeout_ms);
        });
        let race = js_sys::Promise::race(&js_sys::Array::of2(&pong, &timeout));
        Ping::Pending { worker: Rc::downgrade(self), token, race, timer_id }
    }
}

impl Drop for WorkerHandle {
    fn drop(&mut self) {
        let _ = self.worker.remove_event_listener_with_callback("message", self.on_message.as_ref().unchecked_ref());
        let pending = std::mem::take(&mut *self.pending_pings.lock());
        for (_, resolve) in pending {
            let _ = resolve.call1(&JsValue::UNDEFINED, &JsValue::FALSE);
        }
        self.worker.terminate();
    }
}

/// One map's connection to a tile worker instance.
struct Session {
    id: u32,
    instance: usize,
    worker: Rc<WorkerHandle>,
    handlers: Rc<Handlers>,
    /// Whether this session's instance was reported lost.
    lost: Cell<bool>,
    /// Cleared on a per-session `{setupError}` so a failing registry replay
    /// does not respawn replacement Web Workers in a loop.
    allow_respawn: Cell<bool>,
}

impl Session {
    fn open(
        instance: usize,
        worker: &Rc<WorkerHandle>,
        registry_steps: Option<&[WebWorkerRegistryStep]>,
        data_cache_bytes: u32,
        handlers: &Rc<Handlers>,
    ) -> Result<Rc<Session>, String> {
        let id = next_session_id();
        let session = Rc::new(Session {
            id,
            instance,
            worker: Rc::clone(worker),
            handlers: Rc::clone(handlers),
            lost: Cell::new(false),
            allow_respawn: Cell::new(true),
        });
        worker.sessions.lock().insert(id, Rc::downgrade(&session));
        if let Err(error) = worker.open_session(id, registry_steps, data_cache_bytes) {
            worker.sessions.lock().remove(&id);
            return Err(error);
        }
        Ok(session)
    }

    fn lose(&self) {
        self.handlers.lose(self.instance, &self.lost);
    }

    fn lose_on_job(&self, job: JobId, error: String) {
        self.handlers.lose_on_job(self.instance, &self.lost, job, error);
    }

    fn disconnect(&self) {
        if self.worker.sessions.lock().remove(&self.id).is_some() {
            let message = js_sys::Array::of2(&JsValue::from(self.id), &JsValue::NULL);
            let _ = self.worker.worker.post_message(&message);
        }
    }
}

/// Tile worker sessions multiplexed over a shared [`WorkerGroup`]. Dropping it
/// disconnects every session, and once the last connected map drops, the group
/// terminates its Web Workers.
struct SessionInstances {
    sessions: Vec<Rc<Session>>,
    group: Rc<WorkerGroup>,
    registry_steps: Option<Rc<[WebWorkerRegistryStep]>>,
    handlers: Rc<Handlers>,
    on_respawn_error: Box<dyn Fn(usize, String)>,
}

impl WorkerInstances for SessionInstances {
    fn count(&self) -> usize {
        self.sessions.len()
    }

    fn post(&mut self, instance: usize, request: Encoded) {
        let transfer = js_sys::Array::new();
        let frame = frames::write(request, &transfer);
        let Some(session) = self.sessions.get(instance) else {
            return;
        };
        let message = js_sys::Array::of2(&JsValue::from(session.id), &frame);
        if let Err(error) = frames::post_worker(&session.worker.worker, &message, &transfer) {
            tracing::error!(target: log_target::GENERAL, instance, error = ?error, "Posting to a tile worker failed");
            // Its jobs, which it never gets, go to another.
            session.lose();
        }
    }

    fn replace(&mut self, instance: usize) -> bool {
        let Some(current) = self.sessions.get(instance) else {
            return false;
        };
        if !current.allow_respawn.get() {
            current.disconnect();
            return false;
        }
        // Mark the initiating session as handling loss so `replace_if_current`
        // only notifies sibling maps sharing the retired worker.
        current.lost.set(true);
        let worker = match self.group.replace_if_current(instance, &current.worker) {
            Ok(worker) => worker,
            Err(error) => {
                (self.on_respawn_error)(instance, error);
                return false;
            }
        };
        let next = match Session::open(
            instance,
            &worker,
            self.registry_steps.as_deref(),
            self.group.data_cache_bytes,
            &self.handlers,
        ) {
            Ok(session) => session,
            Err(error) => {
                (self.on_respawn_error)(instance, error);
                return false;
            }
        };
        if let Some(slot) = self.sessions.get_mut(instance) {
            slot.disconnect();
            *slot = next;
            true
        } else {
            next.disconnect();
            false
        }
    }
}

impl Drop for SessionInstances {
    fn drop(&mut self) {
        for session in &self.sessions {
            session.disconnect();
        }
    }
}

/// One generation of the pool's Web Workers, with the `spawn` function that
/// started them. Connected maps keep the group alive until they disconnect,
/// then its workers terminate.
struct WorkerGroup {
    spawn: js_sys::Function,
    workers: Mutex<Vec<Rc<WorkerHandle>>>,
    ensure_in_flight: Mutex<Option<js_sys::Promise>>,
    data_cache_bytes: u32,
}

impl WorkerGroup {
    fn is_current(&self, instance: usize, expected: &Rc<WorkerHandle>) -> bool {
        self.workers.lock().get(instance).is_some_and(|current| Rc::ptr_eq(current, expected))
    }

    /// Replaces `workers[instance]` if it is still `expected`, returning the
    /// shared replacement worker and notifying any sibling sessions still
    /// attached to the retired worker.
    fn replace_if_current(&self, instance: usize, expected: &Rc<WorkerHandle>) -> Result<Rc<WorkerHandle>, String> {
        if let Some(current) = self.workers.lock().get(instance)
            && !Rc::ptr_eq(current, expected)
        {
            return Ok(Rc::clone(current));
        }
        let fresh = WorkerHandle::new(start_one(&self.spawn, instance)?);
        let (result, old, swapped) = {
            let mut workers = self.workers.lock();
            match workers.get_mut(instance) {
                Some(slot) if Rc::ptr_eq(slot, expected) => {
                    let old = std::mem::replace(slot, Rc::clone(&fresh));
                    (Rc::clone(&fresh), Some(old), true)
                }
                Some(slot) => (Rc::clone(slot), Some(fresh), false),
                None => (fresh, None, false),
            }
        };
        if swapped {
            expected.lose_all();
        }
        drop(old);
        Ok(result)
    }
}

/// How this instance starts its tile workers' Web Workers.
#[derive(Default)]
struct Pool {
    /// How many to start; by default one fewer than the browser's logical
    /// processors, from one to four.
    count: Option<usize>,
    /// `spawn(instance)` returns a new Web Worker.
    spawn: Option<js_sys::Function>,
    /// Overrides the per-worker data cache budget, in bytes.
    data_cache_bytes: Option<u32>,
    /// Active generation of Web Workers, held weakly so workers terminate once
    /// the last connected map drops.
    workers: Option<Weak<WorkerGroup>>,
    /// Keeps the `document` `visibilitychange` listener alive on window scopes.
    visibility_listener: Option<(web_sys::EventTarget, Closure<dyn FnMut()>)>,
    /// Monotonic session id allocator (starts at 1).
    next_session_id: u32,
}

thread_local! {
    #[expect(clippy::disallowed_types, reason = "thread-local !Send Web Worker pool on single-threaded wasm32")]
    static POOL: std::cell::RefCell<Pool> = std::cell::RefCell::new(Pool::default());
}

fn next_session_id() -> u32 {
    with_pool(|pool| {
        pool.next_session_id = pool.next_session_id.wrapping_add(1).max(1);
        pool.next_session_id
    })
}

/// Sets up the tile workers with the default cache budget.
pub fn configure(count: Option<u32>, spawn: Option<js_sys::Function>) {
    configure_with_cache_bytes(count, spawn, None);
}

/// Sets how this instance starts its tile workers' Web Workers: `count` of
/// them (by default one fewer than the browser's logical processors, from one
/// to four), each from `spawn(instance)`, which returns a Web Worker. Without a
/// `spawn`, none start, and each map side loads its tiles on the instance's
/// thread. Workers terminate once the last connected map disconnects;
/// reconfiguring retires any active pool so already-connected maps finish on
/// the old generation. Each Web Worker receives
/// `{session, module, dataCacheBytes}` per map (with optional `registrySteps`),
/// `[session, frame]` requests, `[session, null]` disconnects, and `{ping}`
/// liveness probes over `Worker.postMessage`. Unless overridden, each map's
/// data caches divide 32 MiB across its workers, with a 4 MiB floor per worker.
#[cfg_attr(feature = "web-exports", wasm_bindgen::prelude::wasm_bindgen(js_name = mlnWebConfigureTileWorkers))]
pub fn configure_with_cache_bytes(count: Option<u32>, spawn: Option<js_sys::Function>, data_cache_bytes: Option<u32>) {
    with_pool(|pool| {
        pool.count = count.map(|count| count as usize);
        pool.spawn = spawn;
        pool.data_cache_bytes = data_cache_bytes;
        pool.workers = None;
    });
}

/// Pings active tile workers over `Worker.postMessage` (answered from the
/// worker's pump slice) and restarts any that do not answer within `timeout_ms`
/// (default 500 ms), recovering from silent background worker preemption.
/// Concurrent calls share the in-flight check. Window scopes run this
/// automatically on `document` `visibilitychange` returning to `visible`;
/// worker-hosted maps and `WebView` hosts can call it directly on resume.
#[cfg_attr(feature = "web-exports", wasm_bindgen::prelude::wasm_bindgen(js_name = mlnWebEnsureTileWorkers))]
pub fn ensure_workers(timeout_ms: Option<u32>) -> js_sys::Promise {
    let Some(group) = with_pool(|pool| pool.workers.as_ref().and_then(Weak::upgrade)) else {
        return js_sys::Promise::resolve(&JsValue::UNDEFINED);
    };
    let in_flight = group.ensure_in_flight.lock().clone();
    if let Some(in_flight) = in_flight {
        return in_flight;
    }
    let timeout_ms = i32::try_from(timeout_ms.unwrap_or(DEFAULT_PING_TIMEOUT_MS)).unwrap_or(i32::MAX).max(1);
    let weak_group = Rc::downgrade(&group);
    let checks: js_sys::Array = group
        .workers
        .lock()
        .iter()
        .enumerate()
        .filter(|(_, worker)| worker.has_live_sessions())
        .map(|(instance, worker)| {
            let weak_group = Weak::clone(&weak_group);
            let weak_worker = Rc::downgrade(worker);
            let ping = worker.ping(timeout_ms);
            JsValue::from(wasm_bindgen_futures::future_to_promise(async move {
                if !await_ping(ping).await
                    && let Some(group) = weak_group.upgrade()
                    && let Some(worker) = weak_worker.upgrade()
                    && group.is_current(instance, &worker)
                    && worker.has_live_sessions()
                {
                    tracing::warn!(
                        target: log_target::GENERAL,
                        instance,
                        timeout_ms,
                        "A tile worker did not answer a liveness ping; restarting it"
                    );
                    if let Err(error) = group.replace_if_current(instance, &worker) {
                        tracing::error!(
                            target: log_target::GENERAL,
                            instance,
                            error = %error,
                            "No tile worker took a lost one's place"
                        );
                        worker.lose_all();
                    }
                }
                Ok(JsValue::UNDEFINED)
            }))
        })
        .collect();
    let promise = wasm_bindgen_futures::future_to_promise(async move {
        let _ = wasm_bindgen_futures::JsFuture::from(js_sys::Promise::all(&checks)).await;
        if let Some(group) = weak_group.upgrade() {
            *group.ensure_in_flight.lock() = None;
        }
        Ok(JsValue::UNDEFINED)
    });
    *group.ensure_in_flight.lock() = Some(promise.clone());
    promise
}

enum Ping {
    Immediate(bool),
    Pending { worker: Weak<WorkerHandle>, token: u32, race: js_sys::Promise, timer_id: JsValue },
}

async fn await_ping(ping: Ping) -> bool {
    match ping {
        Ping::Immediate(alive) => alive,
        Ping::Pending { worker, token, race, timer_id } => {
            let alive = wasm_bindgen_futures::JsFuture::from(race).await.is_ok_and(|value| value.is_truthy());
            clear_timeout(&timer_id);
            if let Some(worker) = worker.upgrade() {
                worker.pending_pings.lock().remove(&token);
            }
            alive
        }
    }
}

fn watch_visibility() {
    if with_pool(|pool| pool.visibility_listener.is_some()) {
        return;
    }
    let Ok(target) = js_sys::Reflect::get(&js_sys::global(), &JsValue::from_str("document"))
        .and_then(JsCast::dyn_into::<web_sys::EventTarget>)
    else {
        return;
    };
    let doc = target.clone();
    let listener = Closure::<dyn FnMut()>::new(move || {
        if js_sys::Reflect::get(&doc, &JsValue::from_str("visibilityState")).ok().and_then(|s| s.as_string()).as_deref()
            == Some("visible")
        {
            let _ = ensure_workers(None);
        }
    });
    if target.add_event_listener_with_callback("visibilitychange", listener.as_ref().unchecked_ref()).is_ok() {
        with_pool(|pool| pool.visibility_listener = Some((target, listener)));
    }
}

fn with_pool<R>(f: impl FnOnce(&mut Pool) -> R) -> R {
    POOL.with(|pool| f(&mut pool.borrow_mut()))
}

fn default_count() -> usize {
    let navigator = js_sys::Reflect::get(&js_sys::global(), &JsValue::from_str("navigator")).ok();
    let processors = navigator
        .and_then(|navigator| js_sys::Reflect::get(&navigator, &JsValue::from_str("hardwareConcurrency")).ok())
        .and_then(|count| count.as_f64())
        .unwrap_or(2.0) as usize;
    processors.saturating_sub(1).clamp(1, 4)
}

fn start(
    count: Option<usize>,
    spawn: Option<js_sys::Function>,
    data_cache_bytes: Option<u32>,
) -> Result<WorkerGroup, String> {
    let count = count.unwrap_or_else(default_count);
    if count == 0 {
        return Err("the instance was configured with no tile workers".to_owned());
    }
    let Some(spawn) = spawn else {
        return Err("no tile worker spawn was set (`mlnWebConfigureTileWorkers`)".to_owned());
    };
    let workers = (0..count)
        .map(|instance| Ok(WorkerHandle::new(start_one(&spawn, instance)?)))
        .collect::<Result<Vec<_>, String>>()?;
    let data_cache_bytes = data_cache_bytes.unwrap_or_else(|| ((32 << 20) / count).max(4 << 20) as u32);
    Ok(WorkerGroup { spawn, workers: Mutex::new(workers), ensure_in_flight: Mutex::new(None), data_cache_bytes })
}

fn start_one(spawn: &js_sys::Function, instance: usize) -> Result<web_sys::Worker, String> {
    let value = spawn
        .call1(&JsValue::NULL, &JsValue::from(instance as u32))
        .map_err(|error| format!("spawn() threw {error:?}"))?;
    value.dyn_into::<web_sys::Worker>().map_err(|value| format!("spawn({instance}) did not return a Worker: {value:?}"))
}

/// Converts the registry setup steps to descriptors for the tile worker.
fn registry_steps_array(steps: &[WebWorkerRegistryStep]) -> js_sys::Array {
    steps
        .iter()
        .map(|step| {
            let entry = js_sys::Object::new();
            match step {
                WebWorkerRegistryStep::Builtins => {
                    let _ = js_sys::Reflect::set(&entry, &JsValue::from_str("kind"), &JsValue::from_str("builtins"));
                }
                WebWorkerRegistryStep::ExperimentalStyle => {
                    let _ = js_sys::Reflect::set(
                        &entry,
                        &JsValue::from_str("kind"),
                        &JsValue::from_str("experimentalStyle"),
                    );
                }
                WebWorkerRegistryStep::Plugin(plugin) => {
                    let _ = js_sys::Reflect::set(&entry, &JsValue::from_str("kind"), &JsValue::from_str("plugin"));
                    let _ = js_sys::Reflect::set(&entry, &JsValue::from_str("module"), &plugin.module);
                    let config = js_sys::Uint8Array::from(plugin.config.as_slice());
                    let _ = js_sys::Reflect::set(&entry, &JsValue::from_str("config"), &config);
                }
            }
            JsValue::from(entry)
        })
        .collect()
}

/// Connects a new map side to the configured Web Worker pool, starting a pool
/// generation on the first connection after [`configure`].
pub(super) fn connect_workers(
    registry: Arc<Registry>,
    registry_steps: Option<Rc<[WebWorkerRegistryStep]>>,
    on_fatal: impl Fn(usize, JsValue) + 'static,
    on_respawn_error: impl Fn(usize, String) + 'static,
) -> Result<RemoteWorkers, String> {
    let (existing, count, spawn, data_cache_bytes) = with_pool(|pool| {
        (pool.workers.as_ref().and_then(Weak::upgrade), pool.count, pool.spawn.clone(), pool.data_cache_bytes)
    });
    let (group, created) = match existing {
        Some(group) => (group, false),
        None => (Rc::new(start(count, spawn, data_cache_bytes)?), true),
    };
    let workers = group.workers.lock().clone();
    // Each worker builds its own registry, including when a lost worker
    // reopens the session. A default plan normally omits the built-ins step.
    let registry_steps = if registry.style().experimental_style() {
        let mut steps = registry_steps.as_deref().unwrap_or(&[WebWorkerRegistryStep::Builtins]).to_vec();
        steps.push(WebWorkerRegistryStep::ExperimentalStyle);
        Some(steps.into())
    } else {
        registry_steps
    };
    let steps_slice = registry_steps.as_deref();
    let mut opened: Vec<(u32, Rc<WorkerHandle>)> = Vec::with_capacity(workers.len());
    for worker in workers {
        let id = next_session_id();
        if let Err(error) = worker.open_session(id, steps_slice, group.data_cache_bytes) {
            for (opened_id, opened_worker) in opened {
                let message = js_sys::Array::of2(&JsValue::from(opened_id), &JsValue::NULL);
                let _ = opened_worker.worker.post_message(&message);
            }
            return Err(error);
        }
        opened.push((id, worker));
    }
    if created {
        with_pool(|pool| pool.workers = Some(Rc::downgrade(&group)));
    }
    watch_visibility();
    Ok(RemoteWorkers::new(registry, move |sink| {
        let handlers = Rc::new(Handlers { sink, on_fatal: Box::new(on_fatal) });
        let sessions = opened
            .into_iter()
            .enumerate()
            .map(|(instance, (id, worker))| {
                let session = Rc::new(Session {
                    id,
                    instance,
                    worker: Rc::clone(&worker),
                    handlers: Rc::clone(&handlers),
                    lost: Cell::new(false),
                    allow_respawn: Cell::new(true),
                });
                worker.sessions.lock().insert(id, Rc::downgrade(&session));
                session
            })
            .collect();
        Box::new(SessionInstances {
            sessions,
            group,
            registry_steps,
            handlers,
            on_respawn_error: Box::new(on_respawn_error),
        })
    }))
}
