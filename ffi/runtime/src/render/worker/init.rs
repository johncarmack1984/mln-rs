use std::sync::Arc;

use mln_engine::exec::event_queue::Waker;
use mln_engine::target::{RendererFactory, TargetPlan, TargetSession, physical_size};
use mln_engine::{RendererEvent, RendererEvents};
use mln_style::error::Error;

use super::Worker;
#[cfg(target_family = "wasm")]
use crate::render::session::SessionId;
use crate::render::session::SessionShared;
#[cfg(has_wasm_webgpu)]
use crate::render::target::Device;
use crate::render::target::SentSurface;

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
    pub(super) fn build(self, events: &RendererEvents) -> Result<TargetSession, Error> {
        let Init { plan, scale_factor, factory, tile_cache_enabled, failure } = self;
        if let Some(failure) = failure {
            return Err(failure);
        }
        let size = plan.size();
        let borrowed_ring = plan.borrowed_ring().cloned();
        let physical = physical_size(size, scale_factor)?;
        let mut local = plan.try_map_surface(SentSurface::receive)?.build(physical, None)?;
        factory.install(&mut local, scale_factor as f32, tile_cache_enabled, &invalidate(events), Some(events));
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
#[cfg(has_webgl)]
fn web_gl_context_restored(shared: &Arc<SessionShared>) -> Option<js_sys::Promise> {
    shared
        .state
        .lock()
        .init
        .as_ref()
        .and_then(|init| init.downcast_ref::<Init>())
        .and_then(|init| init.plan.web_gl_context_restored(SentSurface::canvas))
}

#[cfg(has_webgl)]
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
    #[cfg(has_webgl)]
    if let Some(cancel) = CANCELS.try_with(|cancels| cancels.borrow_mut().remove(&id.0)).ok().flatten() {
        let _ = cancel.call1(&wasm_bindgen::JsValue::UNDEFINED, &wasm_bindgen::JsValue::FALSE);
    }
    #[cfg(not(has_webgl))]
    let _ = id;
}

/// In the browser, starts any async preparation the session's build needs
/// (waiting for a lost WebGL2 context to restore and/or requesting a WebGPU
/// device), calling `on_done` once ready. Returns `false` when nothing is
/// needed.
#[cfg(target_family = "wasm")]
pub(crate) fn start_prepare(shared: &Arc<SessionShared>, on_done: impl FnOnce() + 'static) -> bool {
    let needs_device = needs_web_gpu_device(shared);
    #[cfg(has_webgl)]
    let restored = web_gl_context_restored(shared).map(|restored| {
        let id = shared.id.0;
        let cancelled = js_sys::Promise::new(&mut |resolve, _reject| {
            let _ = CANCELS.try_with(|cancels| cancels.borrow_mut().insert(id, resolve));
        });
        // The claim callback may have detached before this wait existed.
        // Only cancel the WebGL wait. A core resize can still need WebGPU.
        if shared.state.lock().lifecycle == crate::render::session::RenderSessionState::Detaching {
            cancel_preparing(shared.id);
        }
        (id, js_sys::Promise::race(&js_sys::Array::of2(&restored, &cancelled)))
    });
    #[cfg(has_webgl)]
    let waits = restored.is_some();
    #[cfg(not(has_webgl))]
    let waits = false;
    if !needs_device && !waits {
        return false;
    }

    let request_device = move |shared: Arc<SessionShared>, on_done: Box<dyn FnOnce()>| {
        if !needs_device {
            on_done();
            return;
        }
        #[cfg(feature = "webgpu")]
        {
            let promise = Device::request_web_gpu_promise();
            mln_engine::web::settle_promise(&promise, move |outcome| {
                let made = Device::web_gpu_from_request_result(outcome);
                let mut state = shared.state.lock();
                if let Some(init) = state.init.as_mut().and_then(|init| init.downcast_mut::<Init>()) {
                    match made {
                        Ok(device) => init.plan.set_web_gpu_device(device),
                        Err(error) => init.failure = Some(error),
                    }
                }
                drop(state);
                on_done();
            });
        }
        #[cfg(not(feature = "webgpu"))]
        {
            let mut state = shared.state.lock();
            if let Some(init) = state.init.as_mut().and_then(|init| init.downcast_mut::<Init>()) {
                init.failure = Some(Error::unsupported("this build has no WebGPU"));
            }
            drop(state);
            on_done();
        }
    };

    let shared = Arc::clone(shared);
    let on_done: Box<dyn FnOnce()> = Box::new(on_done);
    #[cfg(has_webgl)]
    if let Some((id, restored)) = restored {
        mln_engine::web::settle_promise(&restored, move |outcome| {
            let _ = CANCELS.try_with(|cancels| cancels.borrow_mut().remove(&id));
            if outcome.is_ok_and(|outcome| outcome == wasm_bindgen::JsValue::FALSE) {
                let mut state = shared.state.lock();
                if let Some(init) = state.init.as_mut().and_then(|init| init.downcast_mut::<Init>()) {
                    init.failure = Some(Error::target_lost(
                        "the render session ended before the browser restored its WebGL2 context",
                    ));
                }
                drop(state);
                on_done();
                return;
            }
            request_device(shared, on_done);
        });
        return true;
    }
    request_device(shared, on_done);
    true
}

impl Worker {
    /// The gate covers taking the plan as well as building it. An abandon
    /// that finds the plan still here needn't wait for any graphics calls.
    pub(crate) fn build(shared: &Arc<SessionShared>) -> Option<Worker> {
        let _gate = shared.gate.lock();
        let init = shared.state.lock().init.take()?.downcast::<Init>().ok()?;
        Some(Worker::new(Arc::clone(shared), *init))
    }
}

/// The renderer's waker for queued reporting: it asks the map for an update
/// through `events`, the queue the renderer reports to.
pub(super) fn invalidate(events: &RendererEvents) -> Waker {
    let events = events.clone();
    Arc::new(move || events.push(RendererEvent::Invalidate))
}
