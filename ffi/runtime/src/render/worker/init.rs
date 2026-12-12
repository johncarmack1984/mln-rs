use std::any::Any;
use std::sync::Arc;

use mln_engine::exec::event_queue::Waker;
use mln_engine::target::{RendererFactory, TargetPlan, TargetSession, physical_size};
use mln_engine::{RendererEvent, RendererEvents};
use mln_style::error::Error;

use super::{CoreSession, RendererReporting, Worker};
#[cfg(target_family = "wasm")]
use crate::render::session::SessionId;
use crate::render::session::SessionShared;
#[cfg(has_wasm_webgpu)]
use crate::render::target::Device;
use crate::render::target::SentSurface;
use crate::runtime::{Outbox, RuntimeCore};

/// What a session's thread needs to build its [`TargetSession`].
pub(crate) struct Init {
    pub(crate) plan: TargetPlan<SentSurface>,
    pub(crate) scale_factor: f64,
    pub(crate) factory: RendererFactory,
    pub(crate) tile_cache_enabled: bool,
    /// Why the session's device couldn't be made before the build: in the
    /// browser, whose WebGPU makes devices asynchronously.
    pub(crate) failure: Option<Error>,
}

impl Init {
    /// Builds the thread-local [`TargetSession`] on the rendering thread.
    pub(super) fn build(self, reporting: &RendererReporting) -> Result<TargetSession, Error> {
        let Init { plan, scale_factor, factory, tile_cache_enabled, failure } = self;
        if let Some(failure) = failure {
            return Err(failure);
        }
        let size = plan.size();
        let borrowed_ring = plan.borrowed_ring().cloned();
        let physical = physical_size(size, scale_factor)?;
        let mut local = plan.try_map_surface(SentSurface::receive)?.build(physical, None)?;
        let (waker, event_queue) = reporting.waker_and_queue();
        factory.install(&mut local, scale_factor as f32, tile_cache_enabled, &waker, event_queue);
        Ok(TargetSession::new(local, factory, size, scale_factor, borrowed_ring))
    }
}

/// In the browser, whether `shared`'s pending [`Init`] needs an async WebGPU
/// device before building.
#[cfg(target_family = "wasm")]
fn needs_web_gpu_device(shared: &Arc<SessionShared>) -> bool {
    shared
        .state
        .lock()
        .init
        .as_ref()
        .and_then(|init| init.downcast_ref::<Init>())
        .is_some_and(|init| init.plan.needs_web_gpu_device(SentSurface::presents_with_web_gpu))
}

/// In the browser, a promise that resolves once the browser restores the
/// lost WebGL2 context of the canvas that `shared`'s pending [`Init`]
/// presents to, which its build waits for.
#[cfg(all(target_family = "wasm", feature = "gl"))]
fn web_gl_context_restored(shared: &Arc<SessionShared>) -> Option<js_sys::Promise> {
    shared
        .state
        .lock()
        .init
        .as_ref()
        .and_then(|init| init.downcast_ref::<Init>())
        .and_then(|init| init.plan.web_gl_context_restored(SentSurface::canvas))
}

#[cfg(all(target_family = "wasm", feature = "gl"))]
thread_local! {
    /// What ends the wait of each session that waits for the browser to
    /// restore its canvas's WebGL2 context, by session.
    #[expect(clippy::disallowed_types, reason = "thread-local !Send JS functions on single-threaded wasm32")]
    static CANCELS: std::cell::RefCell<mln_style::hash::HashMap<u64, js_sys::Function>> =
        std::cell::RefCell::default();
}

/// In the browser, ends the wait of session `id` for the browser to restore
/// its canvas's WebGL2 context, as its teardown does: its build fails
/// instead, and its teardown runs.
#[cfg(target_family = "wasm")]
pub(crate) fn cancel_preparing(id: SessionId) {
    #[cfg(feature = "gl")]
    if let Some(cancel) = CANCELS.try_with(|cancels| cancels.borrow_mut().remove(&id.0)).ok().flatten() {
        let _ = cancel.call1(&wasm_bindgen::JsValue::UNDEFINED, &wasm_bindgen::JsValue::FALSE);
    }
    #[cfg(not(feature = "gl"))]
    let _ = id;
}

/// In the browser, what the session's build waits for, unless nothing
/// (`None`): the browser's WebGPU makes the device it needs asynchronously,
/// and a canvas whose WebGL2 context the browser lost waits for the browser
/// to restore it. The future resolves once the device is in the session's
/// [`Init`], or its failure is, and the context is restored, or the session
/// is torn down first ([`cancel_preparing`]).
#[cfg(target_family = "wasm")]
pub(crate) fn prepare(shared: &Arc<SessionShared>) -> Option<impl Future<Output = ()> + 'static> {
    let needs_device = needs_web_gpu_device(shared);
    #[cfg(feature = "gl")]
    let restored = web_gl_context_restored(shared).map(|restored| {
        let id = shared.id.0;
        let cancelled = js_sys::Promise::new(&mut |resolve, _reject| {
            let _ = CANCELS.try_with(|cancels| cancels.borrow_mut().insert(id, resolve));
        });
        (id, js_sys::Promise::race(&js_sys::Array::of2(&restored, &cancelled)))
    });
    #[cfg(feature = "gl")]
    let waits = restored.is_some();
    #[cfg(not(feature = "gl"))]
    let waits = false;
    if !needs_device && !waits {
        return None;
    }
    let shared = Arc::clone(shared);
    Some(async move {
        #[cfg(feature = "gl")]
        if let Some((id, restored)) = restored {
            let outcome = wasm_bindgen_futures::JsFuture::from(restored).await;
            let _ = CANCELS.try_with(|cancels| cancels.borrow_mut().remove(&id));
            if outcome.is_ok_and(|outcome| outcome == wasm_bindgen::JsValue::FALSE) {
                let mut state = shared.state.lock();
                if let Some(init) = state.init.as_mut().and_then(|init| init.downcast_mut::<Init>()) {
                    init.failure = Some(Error::target_lost(
                        "the render session ended before the browser restored its WebGL2 context",
                    ));
                }
                return;
            }
        }
        if !needs_device {
            return;
        }
        #[cfg(feature = "webgpu")]
        let made = Device::request_web_gpu().await;
        #[cfg(not(feature = "webgpu"))]
        let made: Result<mln_engine::target::Device, Error> = Err(Error::unsupported("this build has no WebGPU"));
        let mut state = shared.state.lock();
        if let Some(init) = state.init.as_mut().and_then(|init| init.downcast_mut::<Init>()) {
            match made {
                #[cfg(feature = "webgpu")]
                Ok(device) => init.plan.set_web_gpu_device(device),
                #[cfg(not(feature = "webgpu"))]
                Ok(_) => {}
                Err(error) => init.failure = Some(error),
            }
        }
    })
}

/// Builds a caller-driven session's renderer into `slot`, on the host's
/// graphics thread, before any other work.
pub(crate) fn build_caller(shared: &Arc<SessionShared>, slot: &mut Option<Worker>) {
    let Some(Ok(init)) = shared.state.lock().init.take().map(<Box<dyn Any + Send>>::downcast::<Init>) else {
        return;
    };
    let _call = shared.enter_call();
    let mut outbox = Outbox::default();
    let gate = shared.gate.lock();
    let worker = Worker::new(Arc::clone(shared), *init, &mut outbox);
    *slot = Some(worker);
    drop(gate);
    outbox.deliver();
}

/// Builds a core-worker session's renderer directly into `core.core_sessions`
/// on the runtime's thread, pushing any build-failure delivery onto
/// `runtime_outbox` so it runs with the session's `in_call` flag.
pub(crate) fn build_core(core: &mut RuntimeCore, shared: &Arc<SessionShared>, runtime_outbox: &mut Outbox) {
    let Some(Ok(init)) = shared.state.lock().init.take().map(<Box<dyn Any + Send>>::downcast::<Init>) else {
        return;
    };
    let mut session_outbox = Outbox::default();
    let worker = {
        let _gate = shared.gate.lock();
        Worker::new(Arc::clone(shared), *init, &mut session_outbox)
    };
    core.core_sessions.insert(shared.id, CoreSession::Active(Box::new(worker)));
    let shared = Arc::clone(shared);
    runtime_outbox.push(move || {
        let _call = shared.enter_call();
        session_outbox.deliver();
    });
}

/// The renderer's waker for queued reporting: it asks the map for an update
/// through `events`, the queue the renderer reports to.
pub(super) fn invalidate(events: &RendererEvents) -> Waker {
    let events = events.clone();
    Arc::new(move || events.push(RendererEvent::Invalidate))
}
