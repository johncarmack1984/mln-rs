//! `render_target.h`: the life of a map's attached render target, its frame
//! demands and results, and the work it runs on its driver.

use core::ffi::c_char;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};
#[cfg(not(target_family = "wasm"))]
use std::thread::ThreadId;

#[cfg(not(target_family = "wasm"))]
use ::mln_runtime::frame_pacer::{FramePacer, Limit};
use ::mln_runtime::{
    AttachOptions, ClipDepthRange, DemandMode, DemandOrigin, Driver, DriverWork, FrameDemand, FrameDisposition,
    FrameResult, FrameTransform, Map, RenderSessionState, RenderTarget, ServiceOutcome,
};
use mln_style::collections::VecMap;
use mln_style::error::ErrorKind;
use mln_style::hash::HashMap;
use parking_lot::Mutex;

use crate::abi::{self, Fields};
use crate::callback::Wake;
use crate::completion::{PendingCompletion, Plain};
use crate::error::Error;
#[cfg(not(target_family = "wasm"))]
use crate::generated::abi::KNOWN_FRAME_PACING_OPTION_FIELDS;
use crate::generated::abi::{KNOWN_FRAME_DEMAND_FLAGS, KNOWN_GPU_SYNC_KIND_FLAGS};
use crate::generated::types::{
    MLN_CLIP_DEPTH_RANGE_NEGATIVE_ONE_TO_ONE, MLN_CLIP_DEPTH_RANGE_ZERO_TO_ONE, MLN_FRAME_DEMAND_FORCE,
    MLN_FRAME_DEMAND_WAIT_FOR_UPDATE, MLN_GPU_SYNC_CPU_COMPLETE, MLN_RENDER_ABANDON_DISPOSITION_CLEAN,
    MLN_RENDER_ABANDON_DISPOSITION_QUARANTINED, MLN_RENDER_CAPABILITY_FRAME_ACQUISITION,
    MLN_RENDER_CAPABILITY_PRESENTATION, MLN_RENDER_CAPABILITY_READBACK, MLN_RENDER_DRIVER_CALLER_GRAPHICS_THREAD,
    MLN_RENDER_DRIVER_CORE_WORKER, MLN_RENDER_RESULT_FAILED, MLN_RENDER_RESULT_NO_UPDATE, MLN_RENDER_RESULT_RENDERED,
    MLN_RENDER_RESULT_SUPERSEDED, MLN_RENDER_RESULT_TARGET_NOT_READY, MLN_RENDER_STATE_ABANDONED,
    MLN_RENDER_STATE_ATTACHED, MLN_RENDER_STATE_ATTACHING, MLN_RENDER_STATE_DETACHED, MLN_RENDER_STATE_DETACHING,
    MLN_RENDER_STATE_FAILED, MLN_STATUS_NATIVE_ERROR, MLN_STATUS_OK, MLN_STATUS_TARGET_LOST, mln_completion,
    mln_diagnostic, mln_frame_demand, mln_frame_pacing_options, mln_frame_transform, mln_logical_extent, mln_map,
    mln_map_view, mln_mat4, mln_render_abandon_result, mln_render_attach_options, mln_render_capabilities,
    mln_render_frame_batch, mln_render_frame_batch_view, mln_render_frame_result, mln_render_snapshot, mln_status,
    mln_vec4,
};
#[cfg(not(target_family = "wasm"))]
use crate::generated::types::{MLN_FRAME_PACING_OPTION_MAXIMUM_FRAMES_PER_SECOND, MLN_FRAME_PACING_OPTION_VIEW};
use crate::handles::{self, HandleKind, HandleTable};
use crate::map::{self, MapObject};
use crate::{buffer, events, gpu_device, render_target, view};

/// The queued wakes of the render target attached to a [`MapObject`].
#[derive(Clone)]
pub(crate) struct TargetWakes {
    /// Attachment identifier reported by `mln_runtime::Map::attach_target_with`
    /// to key thread-local driver state independently of re-attachments on the
    /// same `mln_map`.
    pub(crate) id: u64,
    /// Attachment IDs are allocated before competing targets claim the map.
    claim_order: u64,
    /// The wakes that a drain, a demand and a service answer.
    frame_wake: QueuedWake,
    redraw_wake: QueuedWake,
    driver_work_wake: QueuedWake,
    /// Whether the target's driver work finished, so that a service has none to
    /// take.
    driver_work_ended: Arc<AtomicBool>,
}

/// A caller's wake that names a delivery queue, which the call that takes the
/// work it announces answers. Weak, so that the wake's user data goes when
/// the session lets go of the wake, as it would without this.
#[derive(Clone)]
struct QueuedWake(Option<Weak<Wake>>);

impl QueuedWake {
    fn new(wake: &Arc<Wake>) -> Self {
        Self(wake.is_queued().then(|| Arc::downgrade(wake)))
    }

    /// Runs `take`, which takes the work that the wake announces, with the
    /// wake's queued call withdrawn first, so that the call doesn't wake the
    /// caller for work it already took: work that comes after the withdraw
    /// queues it again. A `take` that fails leaves the call as it was.
    fn answer<T>(&self, take: impl FnOnce() -> Result<T, Error>) -> Result<T, Error> {
        let withdrawn = self.0.as_ref().and_then(Weak::upgrade).is_some_and(|wake| wake.withdraw());
        let taken = take();
        if taken.is_err()
            && withdrawn
            && let Some(wake) = self.0.as_ref().and_then(Weak::upgrade)
        {
            wake.notify();
        }
        taken
    }
}

/// The results of one drain, which their batch handle owns.
struct FrameBatch(Box<[mln_render_frame_result]>);

// SAFETY: the results are plain values; their views point nowhere.
unsafe impl Send for FrameBatch {}
// SAFETY: as for `Send`.
unsafe impl Sync for FrameBatch {}

static BATCHES: HandleTable<FrameBatch> = HandleTable::new(HandleKind::RenderFrameBatch);

/// `MLN_FRAME_DEMAND_TOKEN_STILL_IMAGE`: the token of a still image's frame
/// results, which a host's demand can't use.
const STILL_IMAGE_TOKEN: u64 = u64::MAX;

/// `MLN_FRAME_DEMAND_TOKEN_PACED`: the token of the frame results of a frame
/// pacer's demands, which a host's demand can't use.
const PACED_TOKEN: u64 = u64::MAX - 1;

// MARK: - Attach

/// A caller's checked `mln_render_attach_options`.
pub(crate) struct AttachRequest {
    driver: Driver,
    frame_wake: Arc<Wake>,
    redraw_wake: Arc<Wake>,
    has_redraw_wake: bool,
    driver_work_wake: Arc<Wake>,
    #[cfg(has_acquired_frames)]
    pub(crate) producer_sync_kinds: ::mln_runtime::SyncKinds,
    pub(crate) keep_depth: bool,
}

/// Checks a caller's attach options.
///
/// # Safety
///
/// `options` is null or points to a readable struct of the size it declares.
pub(crate) unsafe fn attach_options(options: *const mln_render_attach_options) -> Result<AttachRequest, Error> {
    // SAFETY: the caller's contract.
    let options = unsafe { abi::read_sized(options) }?;
    let driver = match options.driver {
        MLN_RENDER_DRIVER_CORE_WORKER => Driver::CoreWorker,
        MLN_RENDER_DRIVER_CALLER_GRAPHICS_THREAD => Driver::CallerThread,
        _ => return Err(Error::invalid_argument("render driver kind is invalid")),
    };
    if options.producer_sync_kinds & !KNOWN_GPU_SYNC_KIND_FLAGS != 0 {
        return Err(Error::invalid_argument("producer synchronization kinds are invalid"));
    }
    Ok(AttachRequest {
        driver,
        frame_wake: Arc::new(Wake::new(&options.frame_wake)?),
        redraw_wake: Arc::new(Wake::new(&options.redraw_wake)?),
        has_redraw_wake: options.redraw_wake.callback.is_some(),
        driver_work_wake: Arc::new(Wake::new(&options.driver_work_wake)?),
        #[cfg(has_acquired_frames)]
        producer_sync_kinds: gpu_device::sync_kinds(options.producer_sync_kinds),
        keep_depth: options.keep_depth,
    })
}

impl AttachRequest {
    /// Fails with `MLN_STATUS_UNSUPPORTED` unless the caller asked for a core
    /// worker.
    pub(crate) fn require_core_worker(&self, message: &'static str) -> Result<(), Error> {
        if self.driver == Driver::CoreWorker { Ok(()) } else { Err(Error::new(ErrorKind::Unsupported, message)) }
    }

    /// Fails with `MLN_STATUS_UNSUPPORTED` unless the caller asked to drive
    /// the target on its own graphics thread.
    #[cfg(backend_d3d12)]
    pub(crate) fn require_caller_thread(&self, message: &'static str) -> Result<(), Error> {
        if self.driver == Driver::CallerThread { Ok(()) } else { Err(Error::new(ErrorKind::Unsupported, message)) }
    }

    fn wakes(&self) -> [&Arc<Wake>; 3] {
        [&self.frame_wake, &self.redraw_wake, &self.driver_work_wake]
    }
}

/// The runtime's form of a caller's wake.
fn runtime_wake(wake: &Arc<Wake>) -> ::mln_runtime::Wake {
    let wake = Arc::clone(wake);
    Arc::new(move || wake.notify())
}

/// Attaches a target to `map`, stores its wakes on `map`, and completes
/// `reply` with the attach outcome inside the session's driver call. The
/// request's references to the wakes go before the bind task posts, which
/// leaves the session's as the last ones.
pub(crate) fn attach(
    map_handle: mln_map,
    map: &MapObject,
    target: RenderTarget,
    request: AttachRequest,
    reply: ::mln_runtime::Reply<()>,
) -> Result<(), Error> {
    let options = AttachOptions {
        driver: request.driver,
        frame_wake: Some(runtime_wake(&request.frame_wake)),
        redraw_wake: request.has_redraw_wake.then(|| runtime_wake(&request.redraw_wake)),
        driver_work_wake: Some(runtime_wake(&request.driver_work_wake)),
    };
    // Accepted first, so that a wake that the session runs as it starts
    // reaches the caller.
    let mut claims = Some(request.wakes().map(Wake::claim_shared));
    let queued_wakes = [&request.frame_wake, &request.redraw_wake, &request.driver_work_wake].map(QueuedWake::new);
    let mut request = Some(request);
    let sent = map.map.attach_target_with(
        target,
        options,
        |id, claim_order| {
            let [frame_wake, redraw_wake, queued_driver_work_wake] = queued_wakes;
            let retiring_id = {
                let mut slot = map.wakes.lock();
                if slot.as_ref().is_none_or(|current| current.claim_order < claim_order) {
                    slot.replace(TargetWakes {
                        id,
                        claim_order,
                        frame_wake,
                        redraw_wake,
                        driver_work_wake: queued_driver_work_wake,
                        driver_work_ended: Arc::new(AtomicBool::new(false)),
                    })
                    .map(|previous| previous.id)
                } else {
                    Some(id)
                }
            };
            // Preserve service access to a previous caller-driven attachment that
            // was abandoned on its servicing thread and not yet drained before
            // reattaching.
            if let Some(id) = retiring_id {
                mark_retiring_if_servicing(map_handle, id);
            }
            if let Some(claims) = claims.take() {
                for claim in claims {
                    claim.commit();
                }
            }
            request = None;
        },
        reply,
    );
    match sent {
        Ok(()) => Ok(()),
        Err(error) => {
            drop(claims);
            Err(error)
        }
    }
}

// MARK: - State

fn state(state: RenderSessionState) -> u32 {
    match state {
        RenderSessionState::Attaching => MLN_RENDER_STATE_ATTACHING,
        RenderSessionState::Attached => MLN_RENDER_STATE_ATTACHED,
        RenderSessionState::Detaching => MLN_RENDER_STATE_DETACHING,
        RenderSessionState::Detached => MLN_RENDER_STATE_DETACHED,
        RenderSessionState::Failed => MLN_RENDER_STATE_FAILED,
        RenderSessionState::Abandoned => MLN_RENDER_STATE_ABANDONED,
    }
}

/// The status that a session's failure reports.
fn failure_status(failure: Option<&Error>) -> mln_status {
    match failure {
        None => MLN_STATUS_OK,
        Some(error) if error.kind() == ErrorKind::TargetLost => MLN_STATUS_TARGET_LOST,
        Some(_) => MLN_STATUS_NATIVE_ERROR,
    }
}

/// `mln_map_get_render_capabilities()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_get_render_capabilities(
    map: mln_map,
    out_capabilities: *mut mln_render_capabilities,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, non_null(out_capabilities), {
        let capabilities = map::resolve(map)?.map.render_capabilities()?;
        let flag = |set: bool, bit: u32| if set { bit } else { 0 };
        let capabilities = mln_render_capabilities {
            size: size_of::<mln_render_capabilities>() as u32,
            driver: match capabilities.driver {
                Driver::CoreWorker => MLN_RENDER_DRIVER_CORE_WORKER,
                Driver::CallerThread => MLN_RENDER_DRIVER_CALLER_GRAPHICS_THREAD,
            },
            texture_ring_depth: capabilities.texture_ring_depth,
            flags: flag(capabilities.frame_acquisition, MLN_RENDER_CAPABILITY_FRAME_ACQUISITION)
                | flag(capabilities.readback, MLN_RENDER_CAPABILITY_READBACK)
                | flag(capabilities.presentation, MLN_RENDER_CAPABILITY_PRESENTATION),
            // A target whose frames don't leave it has nothing to wait on.
            producer_sync_kind: capabilities
                .producer_sync_kind
                .map_or(MLN_GPU_SYNC_CPU_COMPLETE, gpu_device::sync_kind_value),
            consumer_sync_kinds: gpu_device::sync_flags(capabilities.consumer_sync_kinds),
            export_kind: capabilities
                .export_kind
                .map_or(crate::generated::types::MLN_GPU_EXPORT_KIND_NONE, render_target::export_kind_value),
        };
        // SAFETY: the caller's contract.
        unsafe { abi::write_sized(out_capabilities, &capabilities) }
    })
}

/// `mln_map_get_render_snapshot()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_get_render_snapshot(
    map: mln_map,
    out_snapshot: *mut mln_render_snapshot,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, non_null(out_snapshot), {
        let map_obj = map::resolve(map)?;
        let snapshot = if let Some(snapshot) = map_obj.map.render_snapshot()? {
            mln_render_snapshot {
                size: size_of::<mln_render_snapshot>() as u32,
                state: state(snapshot.state),
                extent: mln_logical_extent {
                    width: snapshot.extent.size.width,
                    height: snapshot.extent.size.height,
                    scale_factor: snapshot.extent.scale_factor,
                },
                generation: snapshot.generation,
                frame_generation: snapshot.frame_generation,
                acquired_frame_count: snapshot.acquired_frames,
                failure_status: failure_status(snapshot.failure.as_ref()),
                has_target: snapshot.has_target,
            }
        } else {
            let extent = map_obj.map.snapshot().map_or(
                mln_logical_extent { width: 0, height: 0, scale_factor: map_obj.map.scale_factor() },
                |snap| mln_logical_extent {
                    width: snap.view.extent.size.width,
                    height: snap.view.extent.size.height,
                    scale_factor: snap.view.extent.scale_factor,
                },
            );
            mln_render_snapshot {
                size: size_of::<mln_render_snapshot>() as u32,
                state: MLN_RENDER_STATE_DETACHED,
                extent,
                generation: 0,
                frame_generation: 0,
                acquired_frame_count: 0,
                failure_status: MLN_STATUS_OK,
                has_target: false,
            }
        };
        // SAFETY: the caller's contract.
        unsafe { abi::write_sized(out_snapshot, &snapshot) }
    })
}

/// `mln_map_get_render_failure()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_get_render_failure(
    map: mln_map,
    out_message: *mut c_char,
    message_capacity: usize,
    out_message_length: *mut usize,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        let map_obj = map::resolve(map)?;
        let failure = map_obj.map.render_snapshot()?.and_then(|snapshot| snapshot.failure);
        let message = failure.as_ref().map_or("", Error::message);
        let names = ("out_message", "out_message_length");
        // SAFETY: the caller's contract.
        unsafe { buffer::write_text(message, out_message, message_capacity, out_message_length, names) }
    })
}

// MARK: - Frames

/// `mln_map_demand_frame()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_demand_frame(
    map: mln_map,
    demand: *const mln_frame_demand,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let demand = unsafe { abi::read_sized(demand) }?;
        let flags = Fields::new(demand.flags, KNOWN_FRAME_DEMAND_FLAGS, "mln_frame_demand.flags")?;
        let mode = match (flags.get(MLN_FRAME_DEMAND_FORCE, ()), flags.get(MLN_FRAME_DEMAND_WAIT_FOR_UPDATE, ())) {
            (None, None) => DemandMode::IfChanged,
            (Some(()), None) => DemandMode::Force,
            (None, Some(())) => DemandMode::WaitForUpdate,
            (Some(()), Some(())) => {
                return Err(Error::invalid_argument("a frame demand that waits for a map update cannot force"));
            }
        };
        match demand.token {
            STILL_IMAGE_TOKEN => return Err(Error::invalid_argument("the token is reserved for still images")),
            PACED_TOKEN => return Err(Error::invalid_argument("the token is reserved for paced frames")),
            _ => {}
        }
        let map_obj = map::resolve(map)?;
        let wakes = map_obj.wakes()?;
        wakes.redraw_wake.answer(|| map_obj.map.demand_frame(FrameDemand::new(mode, demand.token)))
    })
}

/// `mln_map_set_frame_pacing()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_set_frame_pacing(
    map: mln_map,
    options: *const mln_frame_pacing_options,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        #[cfg(target_family = "wasm")]
        {
            let _map_obj = map::resolve(map)?;
            if options.is_null() {
                return Ok(());
            }
            // SAFETY: the caller's contract.
            let _options = unsafe { abi::read_sized(options) }?;
            Err(Error::new(ErrorKind::Unsupported, "the browser drives frames with requestAnimationFrame"))
        }
        #[cfg(not(target_family = "wasm"))]
        {
            let map_obj = map::resolve(map)?;
            let pacer = if options.is_null() {
                None
            } else {
                // SAFETY: the caller's contract.
                let options = unsafe { abi::read_sized(options) }?;
                Some(frame_pacer(&options)?)
            };
            map_obj.map.set_frame_pacer(pacer)?;
            Ok(())
        }
    })
}

/// A pacer of the display that `options` names, at its frame rate limit.
#[cfg(not(target_family = "wasm"))]
fn frame_pacer(options: &mln_frame_pacing_options) -> Result<Arc<FramePacer>, Error> {
    let fields = Fields::new(options.fields, KNOWN_FRAME_PACING_OPTION_FIELDS, "mln_frame_pacing_options.fields")?;
    let limit = match fields.get(MLN_FRAME_PACING_OPTION_MAXIMUM_FRAMES_PER_SECOND, options.maximum_frames_per_second) {
        Some(frames_per_second) => Some(Limit::new(frames_per_second).ok_or_else(|| {
            Error::invalid_argument("mln_frame_pacing_options.maximum_frames_per_second must be greater than zero")
        })?),
        None => None,
    };
    let Some(view) = fields.get(MLN_FRAME_PACING_OPTION_VIEW, options.view) else {
        return FramePacer::new(limit);
    };
    let view = core::ptr::NonNull::new(view)
        .ok_or_else(|| Error::invalid_argument("mln_frame_pacing_options.view must not be null"))?;
    #[cfg(any(target_os = "macos", target_os = "ios", target_os = "tvos"))]
    {
        // SAFETY: the header's contract makes the view an NSView or a UIView.
        unsafe { FramePacer::for_view(view, limit) }
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "tvos")))]
    {
        let _ = view;
        Err(Error::new(ErrorKind::Unsupported, "mln_frame_pacing_options.view needs macOS, iOS or tvOS"))
    }
}

fn disposition(disposition: FrameDisposition) -> u32 {
    match disposition {
        FrameDisposition::Rendered => MLN_RENDER_RESULT_RENDERED,
        FrameDisposition::NoUpdate => MLN_RENDER_RESULT_NO_UPDATE,
        FrameDisposition::TargetNotReady => MLN_RENDER_RESULT_TARGET_NOT_READY,
        FrameDisposition::Superseded => MLN_RENDER_RESULT_SUPERSEDED,
        FrameDisposition::Failed => MLN_RENDER_RESULT_FAILED,
    }
}

/// The `mln_render_frame_result.token` of a demand of `origin`.
fn demand_token(origin: DemandOrigin) -> u64 {
    match origin {
        DemandOrigin::Host(token) => token,
        DemandOrigin::Paced => PACED_TOKEN,
        DemandOrigin::StillImage => STILL_IMAGE_TOKEN,
    }
}

pub(crate) fn frame_result(result: &FrameResult) -> mln_render_frame_result {
    let view = match &result.view {
        Some(view) => view::from_map_view(view),
        // SAFETY: zeros are a valid `mln_map_view`, of no size, as a result
        // that rendered nothing has.
        None => unsafe { core::mem::zeroed::<mln_map_view>() },
    };
    mln_render_frame_result {
        size: size_of::<mln_render_frame_result>() as u32,
        disposition: disposition(result.disposition),
        token: demand_token(result.origin),
        map_update_generation: result.map_update_generation,
        generation: result.generation,
        frame_generation: result.frame_generation,
        needs_repaint: result.needs_repaint,
        view,
        mode: events::render_mode(result.mode),
        frame_transform: result.transform.as_ref().map_or_else(
            // SAFETY: zeros are a valid `mln_frame_transform`, as a result
            // that rendered nothing has.
            || unsafe { core::mem::zeroed::<mln_frame_transform>() },
            frame_transform,
        ),
    }
}

/// The `mln_frame_transform` of where a frame drew the map, which frame
/// results and custom layers report.
pub(crate) fn frame_transform(transform: &FrameTransform) -> mln_frame_transform {
    let column = |index: usize| {
        let [x, y, z, w] = transform.matrix.col(index).to_array();
        mln_vec4 { x, y, z, w }
    };
    mln_frame_transform {
        matrix: mln_mat4 { x: column(0), y: column(1), z: column(2), w: column(3) },
        clip_depth_range: match transform.clip_depth_range {
            ClipDepthRange::ZeroToOne => MLN_CLIP_DEPTH_RANGE_ZERO_TO_ONE,
            ClipDepthRange::NegativeOneToOne => MLN_CLIP_DEPTH_RANGE_NEGATIVE_ONE_TO_ONE,
        },
        near_distance: transform.near_distance,
        far_distance: transform.far_distance,
        far_depth: transform.far_depth,
        globe: transform.globe,
    }
}

/// `mln_map_drain_frame_results()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_drain_frame_results(
    map: mln_map,
    out_batch: *mut mln_render_frame_batch,
    out_view: *mut mln_render_frame_batch_view,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, non_null(out_view), {
        // SAFETY: the caller's contract.
        let out_batch = unsafe { handles::out_handle(out_batch, "out_batch") }?;
        let map_obj = map::resolve(map)?;
        let mut view = mln_render_frame_batch_view {
            size: size_of::<mln_render_frame_batch_view>() as u32,
            result_size: size_of::<mln_render_frame_result>() as u32,
            results: core::ptr::null(),
            result_count: 0,
        };
        // A view too small fails before the drain takes the results.
        // SAFETY: the caller's contract.
        unsafe { abi::write_sized(out_view, &view) }?;
        let Some(wakes) = map_obj.wakes.lock().clone() else {
            return Ok(());
        };
        let results = wakes.frame_wake.answer(|| map_obj.map.drain_frame_results())?;
        if results.is_empty() {
            return Ok(());
        }
        let results: Box<[_]> = results.iter().map(frame_result).collect();
        let batch = Arc::new(FrameBatch(results));
        view.results = batch.0.as_ptr();
        view.result_count = batch.0.len();
        *out_batch = BATCHES.insert(batch)?;
        // SAFETY: the caller's contract.
        unsafe { abi::write_sized(out_view, &view) }
    })
}

/// Disposes of `batch`, as `mln_handle_dispose()` does.
pub(crate) fn dispose_batch(batch: mln_render_frame_batch) -> Result<(), Error> {
    BATCHES.retire(batch).map(drop)
}

// MARK: - Work

/// `mln_map_release_target()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_release_target(
    map: mln_map,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        unsafe {
            map::query(map, completion, Map::release_target, |sync| sync.map(|sync| Plain(gpu_device::c_sync(sync))))
        }
    })
}

/// `mln_map_render_barrier()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_render_barrier(
    map: mln_map,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        unsafe { map::query(map, completion, Map::render_barrier, |()| ()) }
    })
}

/// `mln_map_reduce_memory_use()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_reduce_memory_use(
    map: mln_map,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        unsafe { map::query(map, completion, Map::reduce_memory_use, |()| ()) }
    })
}

/// `mln_map_clear_data()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_clear_data(
    map: mln_map,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        unsafe { map::query(map, completion, Map::clear_data, |()| ()) }
    })
}

// MARK: - Driver work

thread_local! {
    /// The driver work of the caller-driven attachments that this thread
    /// services, from its first service of each until the work finishes.
    static DRIVERS: Drivers = Drivers::default();
}

/// A thread's driver work, which stays on the thread: the renderers and
/// graphics objects live there. A thread that ends with work it didn't finish
/// leaks it, with the graphics objects, since freeing them needs the thread's
/// other locals, which may be gone by then.
#[derive(Default)]
#[expect(clippy::disallowed_types, reason = "thread-local !Send driver work map")]
struct Drivers(std::cell::RefCell<HashMap<u64, Driving>>);

impl Drop for Drivers {
    fn drop(&mut self) {
        for (_, driving) in self.0.get_mut().drain() {
            std::mem::forget(driving.work);
        }
    }
}

/// An attachment's driver work on this thread, and the wake that its services
/// answer.
#[derive(Clone)]
struct Driving {
    work: Rc<DriverWork>,
    wake: QueuedWake,
}

/// The thread that services each caller-driven attachment, from its first
/// service until its driver work finishes, which outlasts a release of the
/// map handle.
#[cfg(not(target_family = "wasm"))]
static SERVICING: Mutex<VecMap<u64, ThreadId>> = Mutex::new(VecMap::new());

/// Caller-driven attachments whose teardown is still being serviced after
/// `mln_map_release()`, `mln_handle_dispose()`, or an abandon followed by
/// reattaching a replacement target.
static RETIRING_MAPS: Mutex<VecMap<mln_map, Vec<u64>>> = Mutex::new(VecMap::new());

fn is_servicing(attachment_id: u64) -> bool {
    #[cfg(not(target_family = "wasm"))]
    {
        SERVICING.lock().contains_key(&attachment_id)
    }
    #[cfg(target_family = "wasm")]
    {
        DRIVERS.with(|drivers| drivers.0.borrow().contains_key(&attachment_id))
    }
}

pub(crate) fn mark_retiring(map: mln_map, attachment_id: u64) {
    let mut retiring = RETIRING_MAPS.lock();
    let ids = retiring.entry(map).or_default();
    if !ids.contains(&attachment_id) {
        ids.push(attachment_id);
    }
}

pub(crate) fn mark_retiring_if_servicing(map: mln_map, attachment_id: u64) {
    if is_servicing(attachment_id) {
        mark_retiring(map, attachment_id);
    }
}

pub(crate) fn clear_retiring(map: mln_map, attachment_id: u64) {
    // Keep the retired entry serviceable while `DriverWork` is still active on
    // its servicing thread (for example, when an open `FrameView` waits for one
    // more service after map removal); `service()` removes both entries once
    // `work.is_finished()`.
    if is_servicing(attachment_id) {
        return;
    }
    let mut retiring = RETIRING_MAPS.lock();
    if let Some(ids) = retiring.get_mut(&map) {
        ids.retain(|&id| id != attachment_id);
        if ids.is_empty() {
            retiring.remove(&map);
        }
    }
}

/// Services any retiring attachments for `map` owned by this thread, skipping
/// `skip` when the caller will service that attachment itself.
fn service_retiring_on_this_thread(map: mln_map, skip: Option<u64>) {
    let ids = RETIRING_MAPS.lock().get(&map).cloned().unwrap_or_default();
    for id in ids {
        if skip == Some(id) {
            continue;
        }
        let Some(Driving { work, wake }) = DRIVERS.with(|drivers| drivers.0.borrow().get(&id).cloned()) else {
            continue;
        };
        let _ = wake.answer(|| work.service());
        if work.is_finished() {
            DRIVERS.with(|drivers| drivers.0.borrow_mut().remove(&id));
            #[cfg(not(target_family = "wasm"))]
            SERVICING.lock().remove(&id);
            clear_retiring(map, id);
        }
    }
}

/// Fails unless `attachment_id`'s driver work is this thread's, or no thread's
/// yet.
#[cfg(not(target_family = "wasm"))]
fn check_servicing_thread(servicing: &VecMap<u64, ThreadId>, attachment_id: u64) -> Result<(), Error> {
    match servicing.get(&attachment_id) {
        Some(thread) if *thread != std::thread::current().id() => {
            Err(Error::wrong_thread("render driver work belongs to the thread that first serviced it"))
        }
        _ => Ok(()),
    }
}

/// Takes `map_obj`'s driver work for this thread, at its first service, or none
/// once the work finished.
fn take_driver_work(map_obj: &MapObject, wakes: &TargetWakes) -> Result<Option<Driving>, Error> {
    let attachment_id = wakes.id;
    #[cfg(not(target_family = "wasm"))]
    check_servicing_thread(&SERVICING.lock(), attachment_id)?;
    if map_obj.map.render_capabilities()?.driver == Driver::CoreWorker {
        return Err(Error::invalid_state("render target is driven by its own core worker"));
    }
    #[cfg(not(target_family = "wasm"))]
    let mut servicing = SERVICING.lock();
    // Another thread may have taken it meanwhile.
    #[cfg(not(target_family = "wasm"))]
    check_servicing_thread(&servicing, attachment_id)?;
    if wakes.driver_work_ended.load(Ordering::Acquire) {
        return Ok(None);
    }
    let work = match map_obj.map.take_driver_work() {
        Ok(work) => work,
        Err(_)
            if matches!(
                map_obj.map.render_snapshot().ok().flatten().map(|snapshot| snapshot.state),
                Some(RenderSessionState::Detached | RenderSessionState::Abandoned)
            ) =>
        {
            wakes.driver_work_ended.store(true, Ordering::Release);
            return Ok(None);
        }
        Err(err) => return Err(err),
    };
    let driving = Driving { work: Rc::new(work), wake: wakes.driver_work_wake.clone() };
    #[cfg(not(target_family = "wasm"))]
    {
        servicing.insert(attachment_id, std::thread::current().id());
        drop(servicing);
    }
    DRIVERS.with(|drivers| drivers.0.borrow_mut().insert(attachment_id, driving.clone()));
    Ok(Some(driving))
}

/// `mln_map_service_driver_work()`: the first service on a thread takes the
/// attachment's driver work, and the thread keeps it until it finishes,
/// through a release of the map handle.
///
/// # Safety
///
/// `out_diagnostic` is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_service_driver_work(
    map: mln_map,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        match service(map)? {
            ServiceOutcome::Ran => Ok(()),
            ServiceOutcome::Ended => ended_service(map),
        }
    })
}

fn service(map: mln_map) -> Result<ServiceOutcome, Error> {
    let (attachment_id, live) = if let Some(object) = map::find(map)? {
        let wakes = object.wakes()?;
        service_retiring_on_this_thread(map, Some(wakes.id));
        (wakes.id, Some((object, wakes)))
    } else {
        let retiring_ids = RETIRING_MAPS.lock().get(&map).cloned().unwrap_or_default();
        let id = retiring_ids
            .iter()
            .copied()
            .find(|id| DRIVERS.with(|drivers| drivers.0.borrow().contains_key(id)))
            .or_else(|| retiring_ids.first().copied());
        let Some(id) = id else {
            return Err(map::resolve(map).err().unwrap_or_else(|| {
                Error::invalid_state("mln_map handle is stale; the object it named has been released")
            }));
        };
        service_retiring_on_this_thread(map, Some(id));
        (id, None)
    };
    let Driving { work, wake } =
        if let Some(driving) = DRIVERS.with(|drivers| drivers.0.borrow().get(&attachment_id).cloned()) {
            driving
        } else {
            #[cfg(not(target_family = "wasm"))]
            check_servicing_thread(&SERVICING.lock(), attachment_id)?;
            let Some((object, wakes)) = live.as_ref() else {
                return Err(Error::invalid_state("mln_map handle is stale; the object it named has been released"));
            };
            match take_driver_work(object, wakes)? {
                Some(driving) => driving,
                None => return Ok(ServiceOutcome::Ended),
            }
        };
    // The service may run the host's callbacks, which may service maps on
    // this thread: nothing here is borrowed meanwhile.
    let serviced = wake.answer(|| work.service());
    if work.is_finished() {
        if let Some((_, wakes)) = &live {
            wakes.driver_work_ended.store(true, Ordering::Release);
        }
        DRIVERS.with(|drivers| drivers.0.borrow_mut().remove(&attachment_id));
        #[cfg(not(target_family = "wasm"))]
        SERVICING.lock().remove(&attachment_id);
        clear_retiring(map, attachment_id);
    }
    serviced
}

/// What a service of `map` reports once its driver work ended: nothing to do
/// for a detached target, and a lost target for an abandoned one.
fn ended_service(map: mln_map) -> Result<(), Error> {
    match map::resolve(map)?.map.render_snapshot().ok().flatten().map(|snapshot| snapshot.state) {
        Some(RenderSessionState::Detached) => Ok(()),
        Some(RenderSessionState::Abandoned) => {
            Err(Error::new(ErrorKind::TargetLost, "the render target was abandoned"))
        }
        _ => Err(Error::invalid_state("the render target ended")),
    }
}

// MARK: - Lifecycle

/// `mln_map_detach_target()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_detach_target(
    map: mln_map,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        let map_obj = map::resolve(map)?;
        // SAFETY: the caller's contract.
        let pending = unsafe { PendingCompletion::new(completion) }?;
        map_obj.map.detach_target(crate::runtime::command_reply(Some(pending)))?;
        Ok(())
    })
}

/// `mln_map_abandon_target()`: without `keep_graphics`, a target keeps its
/// graphics objects only when it is driven by the caller's thread and
/// abandoned on another.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_abandon_target(
    map: mln_map,
    keep_graphics: bool,
    out_result: *mut mln_render_abandon_result,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, non_null(out_result), {
        // Checked before the abandon, which can't be undone.
        // SAFETY: the caller's contract.
        unsafe { abi::write_sized(out_result, &abandon_result(0)) }?;
        let map = &map::resolve(map)?.map;
        let kept = if keep_graphics { map.abandon_target_keeping_graphics() } else { map.abandon_target() }?;
        // SAFETY: the caller's contract, checked above.
        unsafe { abi::write_sized(out_result, &abandon_result(kept)) }
    })
}

/// What an abandon reports when it kept `kept` graphics objects until the
/// process exits.
pub(crate) fn abandon_result(kept: u32) -> mln_render_abandon_result {
    mln_render_abandon_result {
        size: size_of::<mln_render_abandon_result>() as u32,
        disposition: if kept == 0 {
            MLN_RENDER_ABANDON_DISPOSITION_CLEAN
        } else {
            MLN_RENDER_ABANDON_DISPOSITION_QUARANTINED
        },
        quarantined_resource_count: kept,
        reserved: 0,
    }
}

#[cfg(test)]
mod pacing_tests;

#[cfg(test)]
#[path = "render_session_tests.rs"]
pub(crate) mod tests;
