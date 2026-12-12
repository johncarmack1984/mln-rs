use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use mln_engine::camera::LogicalExtent;
use mln_engine::target::RingState;
use mln_style::error::Error;
use parking_lot::Mutex;

use super::shared::{SessionId, SessionShared, SessionState};
use super::{RenderSessionCapabilities, RenderSessionState};
use crate::completion::Reply;
use crate::map::Map;
use crate::render::target::{AttachOptions, Driver, RenderTarget, SentSurface, SyncKinds, run_wake};
use crate::render::worker::{Init, SessionQueue, SessionSink};

/// Attaches a render target to `map`, running `on_claim` with the attachment
/// ID and claim sequence before a caller-driven target's driver-work wake
/// is installed. `reply` receives the attach result once the
/// target builds and binds to the map, and is dropped without running if this
/// call returns `Err`.
pub(crate) fn attach(
    map: &Map,
    target: RenderTarget,
    options: AttachOptions,
    on_claim: impl FnOnce(u64, u64),
    reply: Reply<()>,
) -> Result<(), Error> {
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    let id = SessionId(NEXT_ID.fetch_add(1, Ordering::Relaxed));
    let plan = target.plan(options.producer_sync_kinds)?;
    let size = plan.size();
    let presentation = plan.is_presenting();
    let ring = plan.ring().copied();
    let (plan, lease) = plan.map_surface(SentSurface::new).lease_devices();
    let driver_armed = Arc::new(AtomicBool::new(true));
    let (sink, driver_work_wake, caller_driver_work_wake) = match options.driver {
        Driver::CoreWorker => (SessionSink::Core { queue: map.core_queue(), id }, options.driver_work_wake, None),
        Driver::CallerThread => (SessionSink::Caller(SessionQueue::default()), None, options.driver_work_wake),
    };
    let scale_factor = map.scale_factor();
    let thread = Arc::new(std::sync::OnceLock::new());
    if options.driver == Driver::CoreWorker {
        let _ = thread.set(map.runtime_thread());
    }
    let shared = Arc::new(SessionShared {
        id,
        driver: options.driver,
        sink,
        thread,
        state: Mutex::new(SessionState {
            lifecycle: RenderSessionState::Attaching,
            released: false,
            size,
            scale_factor,
            sent_scale_factor: scale_factor,
            generation: map.shared().next_target_generation(),
            frame_generation: 0,
            failure: None,
            has_target: true,
            results: Vec::new(),
            frame_woken: false,
            redraw_armed: true,
            pending_demands: 0,
            pacing: None,
            attach: None,
            detach_waiters: Vec::new(),
            release_waiters: Vec::new(),
            pending: BTreeMap::new(),
            next_work: 0,
            map: Some(Arc::clone(map.shared())),
            init: Some(Box::new(Init {
                plan,
                scale_factor,
                factory: map.renderer_factory(),
                tile_cache_enabled: map.tile_cache_enabled(),
                failure: None,
            })),
            resizes_sent: 0,
            graphics_objects: 0,
            keep_graphics: false,
            abandon_keeps_graphics: false,
            ring: RingState::new(ring.map_or(0, |ring| ring.depth)),
            acquired_frames: 0,
            pending_retargets: 0,
            views: 0,
            viewed_teardown: false,
            frame_wake: options.frame_wake,
            redraw_wake: options.redraw_wake,
            driver_work_wake,
        }),
        gate: Mutex::new(()),
        lease,
        capabilities: RenderSessionCapabilities {
            driver: options.driver,
            texture_ring_depth: ring.map_or(1, |ring| ring.depth as u32),
            frame_acquisition: ring.is_some(),
            readback: !presentation && ring.is_none(),
            presentation,
            producer_sync_kind: ring.map(|ring| ring.producer),
            consumer_sync_kinds: ring.map_or(SyncKinds::NONE, |ring| ring.consumer),
            export_kind: ring.and_then(|ring| ring.export_kind),
        },
        driver_work_taken: AtomicBool::new(false),
        driver_armed,
        awaited_command: Arc::new(AtomicU64::new(u64::MAX)),
        preparing: AtomicBool::new(false),
        in_call: AtomicBool::new(false),
    });
    let commit = || {
        // An unattached resize may have posted while we made the session.
        // Read its scale under the same locks that publish this claim.
        let scale_factor = map.scale_factor();
        let mut state = shared.state.lock();
        state.scale_factor = scale_factor;
        state.sent_scale_factor = scale_factor;
        if let Some(init) = state.init.as_mut().and_then(|init| init.downcast_mut::<Init>()) {
            init.scale_factor = scale_factor;
        }
        state.attach = Some(reply.into_resolver());
        LogicalExtent::new(size, scale_factor)
    };
    match options.driver {
        Driver::CoreWorker => {
            // Hold back the build and its wakes while the host publishes the
            // claim. The host may need the session gate to abandon the target.
            let claim_gate = Arc::new(Mutex::new(()));
            let _claim = claim_gate.lock();
            let claim_order = bind_core(map, &shared, Arc::clone(&claim_gate), commit)?;
            on_claim(id.0, claim_order);
        }
        Driver::CallerThread => {
            let Some(queue) = shared.caller_queue().cloned() else {
                return Err(Error::invalid_state("caller session has no queue"));
            };
            let claim_order = map.claim_and_bind_caller_session(Arc::clone(&shared), queue, commit)?;
            on_claim(id.0, claim_order);
        }
    }
    if options.driver == Driver::CallerThread {
        // Install the caller queue's waker only after `on_claim` has published
        // the attachment (such as the C layer's target wakes), so neither the
        // runtime's initial bind reply nor the initial wake below can run the
        // host's driver-work wake before the host can service the target.
        let active = {
            let mut state = shared.state.lock();
            let active = !matches!(state.lifecycle, RenderSessionState::Detached | RenderSessionState::Abandoned);
            if active
                && let Some(wake) = caller_driver_work_wake
                && let Some(queue) = shared.caller_queue()
            {
                // A wake can retire its own registration. Only run_wake may
                // hold the last reference then, so its drop is caught too.
                let registered = Arc::downgrade(&wake);
                state.driver_work_wake = Some(wake);
                let armed = Arc::clone(&shared.driver_armed);
                queue.set_waker(Some(Arc::new(move || {
                    if armed.swap(false, Ordering::SeqCst)
                        && let Some(wake) = registered.upgrade()
                    {
                        run_wake(wake);
                    }
                })));
            }
            active
        };
        if active {
            #[cfg(target_family = "wasm")]
            prepare_caller_driven(&shared);
            // The first service builds the renderer, which is work that is
            // ready now: this wakes the host, unless a task posted from the
            // runtime's thread woke it already once the waker was installed
            // above.
            shared.sink.wake();
        }
    }
    Ok(())
}

/// Binds a core-worker session directly onto the runtime's [`CoreQueue`].
/// On `wasm32`, when the session needs an async browser WebGPU device, or
/// waits for the browser to restore its canvas's WebGL2 context, it
/// registers a `Preparing` slot on `CoreQueue` and spawns the wait.
fn bind_core(
    map: &Map,
    shared: &Arc<SessionShared>,
    claim_gate: Arc<Mutex<()>>,
    commit: impl FnOnce() -> LogicalExtent,
) -> Result<u64, Error> {
    #[cfg(target_family = "wasm")]
    if let Some(prepared) = crate::render::worker::prepare(shared) {
        let claim_order = map.claim_and_bind_core_session_preparing(Arc::clone(shared), commit)?;
        let shared = Arc::clone(shared);
        let queue = map.core_queue();
        wasm_bindgen_futures::spawn_local(async move {
            prepared.await;
            queue.post(move |core| crate::render::worker::finish_preparing_core(core, &shared));
        });
        return Ok(claim_order);
    }
    map.claim_and_bind_core_session(Arc::clone(shared), claim_gate, commit)
}

/// In the browser, asks for the device that a caller-driven session's build
/// needs, or waits for its canvas's WebGL2 context, as a core worker does
/// before it builds, and wakes the host to service the session once it is
/// there.
#[cfg(target_family = "wasm")]
fn prepare_caller_driven(shared: &Arc<SessionShared>) {
    let Some(prepared) = crate::render::worker::prepare(shared) else { return };
    shared.preparing.store(true, Ordering::SeqCst);
    let shared = Arc::downgrade(shared);
    wasm_bindgen_futures::spawn_local(async move {
        prepared.await;
        if let Some(shared) = shared.upgrade() {
            shared.preparing.store(false, Ordering::SeqCst);
            shared.sink.wake();
        }
    });
}
