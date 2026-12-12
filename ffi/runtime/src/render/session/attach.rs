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
use crate::render::worker::{Init, SessionQueue};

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
    let scale_factor = map.scale_factor();
    let thread = std::sync::OnceLock::new();
    if options.driver == Driver::CoreWorker {
        let _ = thread.set(map.runtime_thread());
    }
    let shared = Arc::new(SessionShared {
        id,
        driver: options.driver,
        queue: SessionQueue::default(),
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
            resizes_started: 0,
            graphics_objects: 0,
            keep_graphics: false,
            abandon_keeps_graphics: false,
            ring: RingState::new(ring.map_or(0, |ring| ring.depth)),
            acquired_frames: 0,
            pending_retargets: 0,
            views: 0,
            views_closed: false,
            viewed_teardown: false,
            frame_wake: options.frame_wake,
            redraw_wake: options.redraw_wake,
            driver_work_wake: options.driver_work_wake,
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
        claim_gate: Mutex::new(()),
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
    // Keep runtime service behind the claim callback, which can abandon
    // the unbuilt target without taking the driver's gate.
    let _claim = (options.driver == Driver::CoreWorker).then(|| shared.claim_gate.lock());
    let claim_order = map.shared().claim_and_bind_session(Arc::clone(&shared), commit)?;
    on_claim(id.0, claim_order);

    #[cfg(target_family = "wasm")]
    prepare_driver(&shared);

    // The caller's first wake publishes work only after the host knows the
    // attachment. Core drivers start when the runtime binds the session.
    if options.driver == Driver::CallerThread {
        let mut state = shared.state.lock();
        if matches!(state.lifecycle, RenderSessionState::Detached | RenderSessionState::Abandoned) {
            let wake = state.driver_work_wake.take();
            drop(state);
            drop(wake);
        } else if let Some(wake) = &state.driver_work_wake {
            let registered = Arc::downgrade(wake);
            shared.set_driver_waker(move || {
                if let Some(wake) = registered.upgrade() {
                    run_wake(wake);
                }
            });
            drop(state);
            shared.queue.wake();
        }
    }
    Ok(())
}

/// Wake the same driver once the browser has supplied its device or
/// restored its WebGL context.
#[cfg(target_family = "wasm")]
fn prepare_driver(shared: &Arc<SessionShared>) {
    if !shared.state.lock().needs_renderer(shared.driver) {
        return;
    }
    let Some(prepared) = crate::render::worker::prepare(shared) else { return };
    shared.preparing.store(true, Ordering::SeqCst);
    let shared = Arc::downgrade(shared);
    wasm_bindgen_futures::spawn_local(async move {
        prepared.await;
        if let Some(shared) = shared.upgrade() {
            shared.preparing.store(false, Ordering::SeqCst);
            shared.queue.wake();
        }
    });
}
