use core::ffi::c_void;
use std::sync::mpsc;

use parking_lot::Condvar;

use super::*;
use crate::completion::tests::discard_warnings;
use crate::diagnostic::tests::{diagnostic, message};
use crate::generated::types::{
    MLN_RENDER_TARGET_KIND_OFFSCREEN, MLN_STATUS_INVALID_ARGUMENT, MLN_STATUS_INVALID_STATE, mln_completion_result,
    mln_logical_size, mln_map_snapshot, mln_offscreen_target, mln_render_target, mln_render_target_data, mln_runtime,
    mln_texture_readback_result, mln_wake,
};
use crate::map::tests::{create_map, options, release_map, style_text};
use crate::map::{mln_map_get_snapshot, mln_map_set_style};
use crate::render_target::mln_map_attach_target;
use crate::runtime::tests::{Waiter, channel_completion, create, release};
use crate::texture::mln_map_read_texture;

const NO_DIAGNOSTIC: *mut mln_diagnostic = core::ptr::null_mut();

/// A header struct of zeros but its `size`.
pub(crate) fn sized<T: abi::Versioned>() -> T {
    // SAFETY: zeros are a valid `T` (the trait's contract).
    let mut value: T = unsafe { core::mem::zeroed() };
    // SAFETY: `size` is the first field (the trait's contract).
    unsafe { (&raw mut value).cast::<u32>().write(size_of::<T>() as u32) };
    value
}

/// How many times the frame wakes of the targets that `attach_options`
/// made have run.
static FRAME_WAKES: Mutex<u64> = Mutex::new(0);
static FRAME_WOKEN: Condvar = Condvar::new();

unsafe extern "C" fn count_frame_wake(_user_data: *mut c_void) {
    *FRAME_WAKES.lock() += 1;
    FRAME_WOKEN.notify_all();
}

/// The frame wakes so far, for [`wait_for_frame_wake`].
pub(crate) fn frame_wakes() -> u64 {
    *FRAME_WAKES.lock()
}

/// Waits until a frame wake runs after the `seen`th.
pub(crate) fn wait_for_frame_wake(seen: u64) {
    let mut wakes = FRAME_WAKES.lock();
    while *wakes == seen {
        FRAME_WOKEN.wait(&mut wakes);
    }
}

/// The options of a target on a core worker, whose frame wake
/// [`wait_for_frame_wake`] waits for.
pub(crate) fn attach_options() -> mln_render_attach_options {
    let frame_wake = mln_wake {
        callback: Some(count_frame_wake),
        user_data: core::ptr::null_mut(),
        release_user_data: None,
        queue: 0,
    };
    mln_render_attach_options { driver: MLN_RENDER_DRIVER_CORE_WORKER, frame_wake, ..sized() }
}

pub(crate) fn snapshot(map: mln_map) -> Result<mln_render_snapshot, mln_status> {
    let mut snapshot = sized::<mln_render_snapshot>();
    // SAFETY: a local snapshot.
    match unsafe { mln_map_get_render_snapshot(map, &raw mut snapshot, NO_DIAGNOSTIC) } {
        MLN_STATUS_OK => Ok(snapshot),
        status => Err(status),
    }
}

/// Drains until a result arrives, waiting for the frame wake between
/// drains.
pub(crate) fn wait_for_result(map: mln_map) -> mln_render_frame_result {
    loop {
        let seen = frame_wakes();
        let mut batch = 0;
        let mut view = sized::<mln_render_frame_batch_view>();
        // SAFETY: local outputs.
        let status = unsafe { mln_map_drain_frame_results(map, &raw mut batch, &raw mut view, NO_DIAGNOSTIC) };
        assert_eq!(status, MLN_STATUS_OK);
        if batch != handles::NULL {
            assert_eq!((view.result_count, view.result_size as usize), (1, size_of::<mln_render_frame_result>()));
            // SAFETY: the batch's one result, live until its disposal.
            let result = unsafe { *view.results };
            crate::base::tests::dispose(batch);
            return result;
        }
        assert!(view.results.is_null());
        wait_for_frame_wake(seen);
    }
}

pub(crate) type Pixel = (mln_status, Option<(u32, u32, [u8; 4])>);

unsafe extern "C" fn send_pixel(user_data: *mut c_void, result: *const mln_completion_result) {
    // SAFETY: the sender that `channel_completion` boxed, and the
    // library's result, with one readback when it succeeded.
    unsafe {
        let sender = &*user_data.cast::<mpsc::Sender<Pixel>>();
        let result = &*result;
        let pixel = (result.status == MLN_STATUS_OK).then(|| {
            let readback = *result.value.cast::<mln_texture_readback_result>();
            let data = core::slice::from_raw_parts(readback.data.data.cast::<u8>(), 4);
            (readback.info.width, readback.info.height, [data[0], data[1], data[2], data[3]])
        });
        let _ = sender.send((result.status, pixel));
    }
}

/// The status of a readback, and the size and first pixel that it read.
pub(crate) fn read_pixel(map: mln_map) -> Pixel {
    let (completion, receiver) = channel_completion::<Pixel>(send_pixel);
    // SAFETY: local arguments, and a completion whose sender the library
    // releases after its call.
    assert_eq!(unsafe { mln_map_read_texture(map, &raw const completion, NO_DIAGNOSTIC) }, MLN_STATUS_OK);
    receiver.recv().unwrap()
}

pub(crate) fn demand(map: mln_map, flags: u32, token: u64) -> mln_status {
    let demand = mln_frame_demand { flags, token, ..sized() };
    // SAFETY: a local demand.
    unsafe { mln_map_demand_frame(map, &raw const demand, NO_DIAGNOSTIC) }
}

/// An offscreen target of `width` by `height` logical pixels.
pub(crate) fn offscreen_target(width: u32, height: u32) -> mln_render_target {
    mln_render_target {
        kind: MLN_RENDER_TARGET_KIND_OFFSCREEN,
        data: mln_render_target_data {
            offscreen: mln_offscreen_target { logical_size: mln_logical_size { width, height } },
        },
        ..sized()
    }
}

/// A runtime and a map with an offscreen target that rendered a frame.
pub(crate) fn rendered_map() -> (mln_runtime, mln_map) {
    let runtime = create();
    let map = create_map(runtime, &options(1.0));
    let target = offscreen_target(16, 16);
    let attached = Waiter::new();
    // SAFETY: local arguments.
    let status = unsafe {
        let options = attach_options();
        mln_map_attach_target(
            map,
            &raw const target,
            0,
            &raw const options,
            &raw const attached.descriptor,
            NO_DIAGNOSTIC,
        )
    };
    assert_eq!((status, attached.status()), (MLN_STATUS_OK, MLN_STATUS_OK));
    assert_eq!(demand(map, MLN_FRAME_DEMAND_FORCE, 1), MLN_STATUS_OK);
    assert_eq!(wait_for_result(map).disposition, MLN_RENDER_RESULT_RENDERED);
    (runtime, map)
}

/// Detaches `map`'s target, and waits until it finishes.
#[cfg_attr(
    not(any(backend_metal, backend_vulkan, backend_gl, backend_d3d12, target_os = "linux", target_env = "ohos")),
    expect(dead_code, reason = "only called by platform/backend target tests")
)]
pub(crate) fn detach_target(map: mln_map) {
    let detached = Waiter::new();
    // SAFETY: a local completion.
    assert_eq!(unsafe { mln_map_detach_target(map, &raw const detached.descriptor, NO_DIAGNOSTIC) }, MLN_STATUS_OK);
    assert_eq!(detached.status(), MLN_STATUS_OK);
}

#[test]
fn an_offscreen_target_renders_reads_back_and_detaches() {
    let runtime = create();
    let map = create_map(runtime, &options(1.0));
    let styled = Waiter::new();
    let style =
        r#"{"version":8,"sources":{},"layers":[{"id":"bg","type":"background","paint":{"background-color":"red"}}]}"#;
    // SAFETY: local arguments.
    let status = unsafe { mln_map_set_style(map, &style_text(style), &raw const styled.descriptor, NO_DIAGNOSTIC) };
    assert_eq!((status, styled.status()), (MLN_STATUS_OK, MLN_STATUS_OK));

    // Before attaching, the render snapshot is detached with no target.
    let before = snapshot(map).unwrap();
    assert_eq!(before.state, MLN_RENDER_STATE_DETACHED);
    assert!(!before.has_target);

    let target = offscreen_target(64, 32);
    let attached = Waiter::new();
    // SAFETY: local arguments.
    let status = unsafe {
        let options = attach_options();
        mln_map_attach_target(
            map,
            &raw const target,
            0,
            &raw const options,
            &raw const attached.descriptor,
            NO_DIAGNOSTIC,
        )
    };
    assert_eq!((status, attached.status()), (MLN_STATUS_OK, MLN_STATUS_OK));
    let attached = snapshot(map).unwrap();
    assert_eq!(attached.state, MLN_RENDER_STATE_ATTACHED);
    assert_eq!((attached.extent.width, attached.extent.height, attached.failure_status), (64, 32, MLN_STATUS_OK));
    assert!(attached.has_target);
    let mut capabilities = sized::<mln_render_capabilities>();
    // SAFETY: local capabilities.
    let status = unsafe { mln_map_get_render_capabilities(map, &raw mut capabilities, NO_DIAGNOSTIC) };
    assert_eq!((status, capabilities.flags), (MLN_STATUS_OK, MLN_RENDER_CAPABILITY_READBACK));

    assert_eq!(read_pixel(map).0, MLN_STATUS_INVALID_STATE);
    let both = MLN_FRAME_DEMAND_FORCE | MLN_FRAME_DEMAND_WAIT_FOR_UPDATE;
    assert_eq!(demand(map, both, 1), MLN_STATUS_INVALID_ARGUMENT);
    assert_eq!(demand(map, 0, STILL_IMAGE_TOKEN), MLN_STATUS_INVALID_ARGUMENT);
    assert_eq!(demand(map, 0, PACED_TOKEN), MLN_STATUS_INVALID_ARGUMENT);
    assert_eq!(demand(map, MLN_FRAME_DEMAND_FORCE, 7), MLN_STATUS_OK);
    let result = wait_for_result(map);
    assert_eq!((result.token, result.disposition), (7, MLN_RENDER_RESULT_RENDERED));
    assert_eq!((result.view.extent.width, result.view.extent.scale_factor), (64, 1.0));
    let expected_pixel = if cfg!(feature = "layer-background") { [255, 0, 0, 255] } else { [0, 0, 0, 0] };
    assert_eq!(read_pixel(map), (MLN_STATUS_OK, Some((64, 32, expected_pixel))));
    let mut out = diagnostic();
    // SAFETY: a local diagnostic.
    let serviced = unsafe { mln_map_service_driver_work(map, &raw mut *out) };
    assert_eq!(serviced, MLN_STATUS_INVALID_STATE);
    assert!(message(&out).contains("core worker"), "{}", message(&out));

    let detached = Waiter::new();
    // SAFETY: a local completion.
    assert_eq!(unsafe { mln_map_detach_target(map, &raw const detached.descriptor, NO_DIAGNOSTIC) }, MLN_STATUS_OK);
    assert_eq!(detached.status(), MLN_STATUS_OK);
    assert_eq!(snapshot(map).unwrap().state, MLN_RENDER_STATE_DETACHED);
    release_map(map);
    assert_eq!(snapshot(map).unwrap_err(), MLN_STATUS_INVALID_STATE);
    release(runtime);
}

#[test]
fn a_render_command_without_a_completion_logs_its_failure_as_a_warning() {
    let runtime = create();
    let map = create_map(runtime, &options(1.0));
    let host = driver_tests::attach_caller_driven(map);
    host.service_until_attached(map);
    let map_obj = map::resolve(map).unwrap();
    let extent = mln_logical_extent { width: 48, height: 48, scale_factor: 1.0 };
    // Queue a discarded resize on the caller-driven session, then abandon on
    // this thread so the failure resolves here where `discard_warnings` listens.
    let warnings = discard_warnings(|| {
        // SAFETY: null completion and diagnostic.
        assert_eq!(unsafe { map::mln_map_resize(map, extent, core::ptr::null(), NO_DIAGNOSTIC) }, MLN_STATUS_OK);
        assert!(map_obj.map.abandon_target().is_ok());
    });
    assert_eq!(
        [format!("discarded command failed status={MLN_STATUS_TARGET_LOST} error=the render session was abandoned")],
        warnings.as_slice()
    );
    drop(map_obj);
    release_map(map);
    release(runtime);
}

#[test]
fn releasing_or_disposing_a_map_detaches_its_attached_target() {
    unsafe extern "C" fn ignore_events(_: *mut c_void, _: *const crate::generated::types::mln_event_batch_view) {}
    unsafe extern "C" fn signal_released(user_data: *mut c_void) {
        // SAFETY: boxed sender handed to the event handler below.
        let sender = unsafe { Box::from_raw(user_data.cast::<mpsc::Sender<()>>()) };
        let _ = sender.send(());
    }

    // Orderly release with an attached target detaches the target cleanly.
    let (runtime, map) = rendered_map();
    release_map(map);
    release(runtime);

    // Disposing a map with an attached target detaches the target in the
    // background and lets its runtime dispose cleanly.
    let (runtime, map) = rendered_map();
    let (done_tx, done_rx) = mpsc::channel::<()>();
    let handler = crate::generated::types::mln_runtime_event_handler {
        size: size_of::<crate::generated::types::mln_runtime_event_handler>() as u32,
        callback: Some(ignore_events),
        user_data: Box::into_raw(Box::new(done_tx)).cast(),
        release_user_data: Some(signal_released),
        queue: 0,
    };
    let registered = Waiter::new();
    // SAFETY: local handler and waiter.
    assert_eq!(
        unsafe {
            crate::runtime::mln_runtime_set_event_handler(
                runtime,
                &raw const handler,
                &raw const registered.descriptor,
                NO_DIAGNOSTIC,
            )
        },
        MLN_STATUS_OK
    );
    assert_eq!(registered.status(), MLN_STATUS_OK);
    let map_snapshot = |map| {
        // SAFETY: zeros are a valid snapshot to overwrite.
        let mut snapshot: mln_map_snapshot = unsafe { core::mem::zeroed() };
        snapshot.size = size_of::<mln_map_snapshot>() as u32;
        // SAFETY: a local snapshot.
        unsafe { mln_map_get_snapshot(map, &raw mut snapshot, NO_DIAGNOSTIC) }
    };
    assert_eq!(map_snapshot(map), MLN_STATUS_OK);
    crate::base::tests::dispose(map);
    assert_eq!(map_snapshot(map), MLN_STATUS_INVALID_STATE);
    crate::base::tests::dispose(runtime);
    // Wait for the disposed runtime to finish tearing down its attached
    // target before the test process exits.
    done_rx.recv().unwrap();
}

#[test]
fn attach_options_check_their_driver_and_sync_kinds() {
    // SAFETY: each pointer is to a local.
    let check = |options: mln_render_attach_options| unsafe { super::attach_options(&raw const options) };
    assert!(check(attach_options()).is_ok());
    let driver = check(mln_render_attach_options { driver: 9, ..attach_options() });
    assert!(driver.err().unwrap().message().contains("driver"));
    let kinds = check(mln_render_attach_options { producer_sync_kinds: 1 << 20, ..attach_options() });
    assert_eq!(kinds.err().unwrap().status(), MLN_STATUS_INVALID_ARGUMENT);
    let queued = mln_wake { callback: None, user_data: core::ptr::null_mut(), release_user_data: None, queue: 5 };
    let wake = check(mln_render_attach_options { frame_wake: queued, ..attach_options() });
    assert_eq!(wake.err().unwrap().status(), MLN_STATUS_INVALID_ARGUMENT);
    // SAFETY: null.
    assert!(unsafe { super::attach_options(core::ptr::null()) }.is_err());
}

#[test]
fn a_result_that_rendered_nothing_has_no_view() {
    let result = FrameResult {
        disposition: FrameDisposition::Superseded,
        origin: DemandOrigin::Host(3),
        map_update_generation: 4,
        generation: 0,
        frame_generation: 0,
        needs_repaint: false,
        view: None,
        mode: ::mln_engine::RenderMode::Partial,
        transform: None,
    };
    let converted = frame_result(&result);
    let fields = (converted.disposition, converted.token, converted.map_update_generation);
    assert_eq!(fields, (MLN_RENDER_RESULT_SUPERSEDED, 3, 4));
    assert_eq!(converted.view.size, 0);
    assert_eq!(converted.frame_transform.clip_depth_range, 0);
}

#[test]
fn a_results_token_tells_who_demanded_it() {
    let cases = [
        (DemandOrigin::Host(0), 0),
        (DemandOrigin::Host(7), 7),
        (DemandOrigin::Paced, PACED_TOKEN),
        (DemandOrigin::StillImage, STILL_IMAGE_TOKEN),
    ];
    for (origin, token) in cases {
        let result = FrameResult {
            disposition: FrameDisposition::NoUpdate,
            origin,
            map_update_generation: 0,
            generation: 0,
            frame_generation: 0,
            needs_repaint: false,
            view: None,
            mode: ::mln_engine::RenderMode::Partial,
            transform: None,
        };
        assert_eq!(frame_result(&result).token, token, "{origin:?}");
    }
}

#[test]
fn an_abandon_that_keeps_graphics_keeps_a_rendered_maps_graphics() {
    let (runtime, map) = rendered_map();
    let mut result = abandon_result(0);
    // SAFETY: each pointer is null or to a local.
    unsafe {
        let status = mln_map_abandon_target(map, true, core::ptr::null_mut(), NO_DIAGNOSTIC);
        assert_eq!(status, MLN_STATUS_INVALID_ARGUMENT);
        let status = mln_map_abandon_target(map, true, &raw mut result, NO_DIAGNOSTIC);
        assert_eq!(status, MLN_STATUS_OK);
    }
    assert_eq!(
        (result.disposition, result.quarantined_resource_count),
        (MLN_RENDER_ABANDON_DISPOSITION_QUARANTINED, 2)
    );
    // SAFETY: as above.
    let again = unsafe { mln_map_abandon_target(map, true, &raw mut result, NO_DIAGNOSTIC) };
    assert_eq!(again, MLN_STATUS_INVALID_STATE);
    release_map(map);
    release(runtime);
}

mod driver_tests {
    use core::ffi::c_void;

    use mln_style::size::Size;
    use parking_lot::Condvar;

    use super::super::*;
    use super::{attach_options, demand, offscreen_target, sized, snapshot, wait_for_result};
    use crate::diagnostic::tests::{diagnostic, message};
    use crate::generated::types::{
        MLN_STATUS_INVALID_STATE, MLN_STATUS_UNSUPPORTED, MLN_STATUS_WRONG_THREAD, mln_wake,
    };
    use crate::map::mln_map_release;
    use crate::map::tests::{create_map, options, release_map};
    use crate::render_target::mln_map_attach_target;
    use crate::runtime::tests::{Waiter, create, release};

    const NO_DIAGNOSTIC: *mut mln_diagnostic = core::ptr::null_mut();

    /// What a caller-driven target told its host: how many times its
    /// driver-work wake ran, and whether its attach completed.
    #[derive(Default)]
    struct Told {
        wakes: usize,
        attached: bool,
    }

    /// The host of a caller-driven target, which hears what it's told.
    #[derive(Default)]
    pub(super) struct Host {
        told: Mutex<Told>,
        changed: Condvar,
    }

    impl Host {
        fn tell(&self, change: impl FnOnce(&mut Told)) {
            change(&mut self.told.lock());
            self.changed.notify_all();
        }

        fn wakes(&self) -> usize {
            self.told.lock().wakes
        }

        /// Waits until `done` holds of what the target told.
        fn wait_until(&self, done: impl Fn(&Told) -> bool) {
            let mut told = self.told.lock();
            while !done(&told) {
                self.changed.wait(&mut told);
            }
        }

        /// Services `map` whenever its wake asks to, until its attach
        /// completes.
        pub(super) fn service_until_attached(&self, map: mln_map) {
            loop {
                let seen = self.wakes();
                if self.told.lock().attached {
                    return;
                }
                assert_eq!(service(map), MLN_STATUS_OK);
                self.wait_until(|told| told.wakes > seen || told.attached);
            }
        }
    }

    unsafe extern "C" fn count(user_data: *mut c_void) {
        // SAFETY: the test's host, which `attach_caller_driven` leaked.
        unsafe { &*user_data.cast::<Host>() }.tell(|told| told.wakes += 1);
    }

    fn service(map: mln_map) -> mln_status {
        // SAFETY: a null diagnostic.
        unsafe { mln_map_service_driver_work(map, NO_DIAGNOSTIC) }
    }

    /// The status and message of a service of `map` on another thread.
    fn service_elsewhere(map: mln_map) -> (mln_status, String) {
        std::thread::spawn(move || {
            let mut out = diagnostic();
            // SAFETY: a local diagnostic.
            let status = unsafe { mln_map_service_driver_work(map, &raw mut *out) };
            (status, message(&out).to_owned())
        })
        .join()
        .unwrap()
    }

    /// Attaches a caller-driven offscreen target to `map`, and returns its
    /// host, which hears its driver-work wake and its attach's completion. The
    /// C API drives an offscreen target on a core worker only, so this
    /// attaches it as `mln_map_attach_target()` does past that check.
    pub(super) fn attach_caller_driven(map: mln_map) -> &'static Host {
        let host: &'static Host = Box::leak(Box::default());
        let wake = mln_wake {
            callback: Some(count),
            user_data: core::ptr::from_ref(host).cast_mut().cast(),
            release_user_data: None,
            queue: 0,
        };
        let options = mln_render_attach_options {
            driver: MLN_RENDER_DRIVER_CALLER_GRAPHICS_THREAD,
            driver_work_wake: wake,
            ..attach_options()
        };
        // SAFETY: local options.
        let request = unsafe { super::super::attach_options(&raw const options) }.unwrap();
        let target = RenderTarget::Offscreen { size: Size::new(16, 16), device: None };
        attach(
            map,
            &map::resolve(map).unwrap(),
            target,
            request,
            ::mln_runtime::Reply::callback(move |_| host.tell(|told| told.attached = true)),
        )
        .unwrap();
        host
    }

    #[test]
    fn a_caller_driven_target_runs_on_the_thread_that_services_it() {
        let runtime = create();
        let map = create_map(runtime, &options(1.0));
        let host = attach_caller_driven(map);
        assert_eq!(snapshot(map).unwrap().state, MLN_RENDER_STATE_ATTACHING);
        host.wait_until(|told| told.wakes > 0);
        assert_eq!(host.wakes(), 1);
        host.service_until_attached(map);
        assert_eq!(snapshot(map).unwrap().state, MLN_RENDER_STATE_ATTACHED);
        let mut capabilities = sized::<mln_render_capabilities>();
        // SAFETY: local capabilities.
        unsafe { mln_map_get_render_capabilities(map, &raw mut capabilities, NO_DIAGNOSTIC) };
        assert_eq!(capabilities.driver, MLN_RENDER_DRIVER_CALLER_GRAPHICS_THREAD);

        assert_eq!(demand(map, MLN_FRAME_DEMAND_FORCE, 1), MLN_STATUS_OK);
        assert_eq!(service(map), MLN_STATUS_OK);
        assert_eq!(wait_for_result(map).disposition, MLN_RENDER_RESULT_RENDERED);

        // Another thread can't take the work over, before or after a release.
        let (status, text) = service_elsewhere(map);
        assert_eq!(status, MLN_STATUS_WRONG_THREAD);
        assert!(text.contains("first serviced"), "{text}");

        // The release detaches the target at its next service, which still
        // takes the released map handle, until the release completes.
        let released = Waiter::new();
        // SAFETY: a local completion.
        let status = unsafe { mln_map_release(map, &raw const released.descriptor, NO_DIAGNOSTIC) };
        assert_eq!(status, MLN_STATUS_OK);
        assert_eq!(service_elsewhere(map).0, MLN_STATUS_WRONG_THREAD);
        assert_eq!(service(map), MLN_STATUS_OK);
        assert_eq!(released.status(), MLN_STATUS_OK);
        assert_eq!(service(map), MLN_STATUS_INVALID_STATE);
        assert_eq!(service_elsewhere(map).0, MLN_STATUS_INVALID_STATE);
        release(runtime);
    }

    #[test]
    fn a_detached_caller_driven_target_has_no_work_until_the_map_is_released() {
        let runtime = create();
        let map = create_map(runtime, &options(1.0));
        let host = attach_caller_driven(map);
        host.service_until_attached(map);

        // The detach runs at the next service, and the services after find
        // nothing to do.
        let detached = Waiter::new();
        // SAFETY: a local completion.
        let status = unsafe { mln_map_detach_target(map, &raw const detached.descriptor, NO_DIAGNOSTIC) };
        assert_eq!(status, MLN_STATUS_OK);
        assert_eq!(service(map), MLN_STATUS_OK);
        assert_eq!(detached.status(), MLN_STATUS_OK);
        assert_eq!(service(map), MLN_STATUS_OK);
        assert_eq!(service(map), MLN_STATUS_OK);
        crate::base::tests::dispose(map);
        assert_eq!(service(map), MLN_STATUS_INVALID_STATE);
        release(runtime);
    }

    #[test]
    fn a_caller_driven_target_ended_before_its_first_service_reports_ended_state() {
        let runtime = create();
        let map = create_map(runtime, &options(1.0));
        let _host = attach_caller_driven(map);
        let detached = Waiter::new();
        // SAFETY: a local completion.
        let status = unsafe { mln_map_detach_target(map, &raw const detached.descriptor, NO_DIAGNOSTIC) };
        assert_eq!(status, MLN_STATUS_OK);
        assert_eq!(detached.status(), MLN_STATUS_OK);
        assert_eq!(service(map), MLN_STATUS_OK);

        let _host = attach_caller_driven(map);
        let mut abandoned = sized::<mln_render_abandon_result>();
        // SAFETY: a local abandon result.
        let status = unsafe { mln_map_abandon_target(map, false, &raw mut abandoned, NO_DIAGNOSTIC) };
        assert_eq!(status, MLN_STATUS_OK);
        assert_eq!(service(map), MLN_STATUS_TARGET_LOST);

        release_map(map);
        release(runtime);
    }

    #[test]
    fn an_abandon_reports_the_graphics_objects_that_a_caller_driven_target_keeps() {
        let runtime = create();
        let map = create_map(runtime, &options(1.0));
        let host = attach_caller_driven(map);
        host.service_until_attached(map);
        assert_eq!(demand(map, MLN_FRAME_DEMAND_FORCE, 1), MLN_STATUS_OK);
        assert_eq!(service(map), MLN_STATUS_OK);
        wait_for_result(map);

        // Off the servicing thread, the target keeps its renderer and its
        // target until the process exits.
        let abandoned = std::thread::spawn(move || {
            let mut result = sized::<mln_render_abandon_result>();
            // SAFETY: a local result.
            let status = unsafe { mln_map_abandon_target(map, false, &raw mut result, NO_DIAGNOSTIC) };
            (status, result.disposition, result.quarantined_resource_count)
        })
        .join()
        .unwrap();
        assert_eq!(abandoned, (MLN_STATUS_OK, MLN_RENDER_ABANDON_DISPOSITION_QUARANTINED, 2));
        // The next service lets go of the target, and each reports the lost
        // target until the map is released or re-attached.
        assert_eq!(service(map), MLN_STATUS_TARGET_LOST);
        assert_eq!(service(map), MLN_STATUS_TARGET_LOST);
        crate::base::tests::dispose(map);
        release(runtime);
    }

    #[test]
    fn an_offscreen_target_refuses_the_callers_thread() {
        let runtime = create();
        let map = create_map(runtime, &options(1.0));
        let target = offscreen_target(16, 16);
        let options =
            mln_render_attach_options { driver: MLN_RENDER_DRIVER_CALLER_GRAPHICS_THREAD, ..attach_options() };
        let attached = Waiter::new();
        // SAFETY: local arguments.
        let status = unsafe {
            mln_map_attach_target(
                map,
                &raw const target,
                0,
                &raw const options,
                &raw const attached.descriptor,
                NO_DIAGNOSTIC,
            )
        };
        assert_eq!(status, MLN_STATUS_UNSUPPORTED);
        attached.unused();
        release_map(map);
        release(runtime);
    }

    #[test]
    fn releasing_a_map_retires_its_wakes_before_the_release_callback_runs() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::mpsc;

        use crate::generated::types::mln_completion_result;

        struct Probe {
            released_wakes: AtomicUsize,
            observed: mpsc::Sender<usize>,
        }

        unsafe extern "C" fn wake_nop(_: *mut c_void) {}
        unsafe extern "C" fn release_wake(user_data: *mut c_void) {
            // SAFETY: pointer to `Probe` alive until after completion.
            let probe = unsafe { &*user_data.cast::<Probe>() };
            probe.released_wakes.fetch_add(1, Ordering::SeqCst);
        }
        unsafe extern "C" fn on_release(user_data: *mut c_void, result: *const mln_completion_result) {
            // SAFETY: pointer to `Probe` alive until after completion.
            let probe = unsafe { &*user_data.cast::<Probe>() };
            // SAFETY: result is valid for the callback.
            assert_eq!(unsafe { (*result).status }, MLN_STATUS_OK);
            probe.observed.send(probe.released_wakes.load(Ordering::SeqCst)).unwrap();
        }

        let runtime = create();
        let map = create_map(runtime, &options(1.0));
        let (tx, rx) = mpsc::channel();
        let probe = Box::new(Probe { released_wakes: AtomicUsize::new(0), observed: tx });
        let probe_ptr = core::ptr::from_ref(&*probe).cast_mut().cast::<c_void>();
        let wake = mln_wake {
            callback: Some(wake_nop),
            user_data: probe_ptr,
            release_user_data: Some(release_wake),
            queue: 0,
        };
        let opts = mln_render_attach_options {
            frame_wake: wake,
            redraw_wake: wake,
            driver_work_wake: wake,
            ..attach_options()
        };
        let target = offscreen_target(16, 16);
        let attached = Waiter::new();
        // SAFETY: local arguments.
        assert_eq!(
            unsafe {
                mln_map_attach_target(
                    map,
                    &raw const target,
                    0,
                    &raw const opts,
                    &raw const attached.descriptor,
                    NO_DIAGNOSTIC,
                )
            },
            MLN_STATUS_OK
        );
        assert_eq!(attached.status(), MLN_STATUS_OK);

        let completion = mln_completion {
            size: size_of::<mln_completion>() as u32,
            callback: Some(on_release),
            user_data: probe_ptr,
            release_user_data: None,
            queue: 0,
        };
        // SAFETY: local arguments.
        assert_eq!(unsafe { mln_map_release(map, &raw const completion, NO_DIAGNOSTIC) }, MLN_STATUS_OK);
        assert_eq!(rx.recv().unwrap(), 3, "all three wakes must release before the release callback runs");
        drop(probe);
        release(runtime);
    }

    #[test]
    fn releasing_a_caller_driven_map_retires_its_wakes_before_the_release_callback_runs() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::mpsc;

        use crate::generated::types::mln_completion_result;

        struct Probe {
            host: Host,
            released_wakes: AtomicUsize,
            observed: mpsc::Sender<usize>,
        }

        unsafe extern "C" fn wake_nop(_: *mut c_void) {}
        unsafe extern "C" fn wake_driver(user_data: *mut c_void) {
            // SAFETY: pointer to `Probe` alive until after completion.
            let probe = unsafe { &*user_data.cast::<Probe>() };
            probe.host.tell(|told| told.wakes += 1);
        }
        unsafe extern "C" fn release_wake(user_data: *mut c_void) {
            // SAFETY: pointer to `Probe` alive until after completion.
            let probe = unsafe { &*user_data.cast::<Probe>() };
            probe.released_wakes.fetch_add(1, Ordering::SeqCst);
        }
        unsafe extern "C" fn on_release(user_data: *mut c_void, result: *const mln_completion_result) {
            // SAFETY: pointer to `Probe` alive until after completion.
            let probe = unsafe { &*user_data.cast::<Probe>() };
            // SAFETY: result is valid for the callback.
            assert_eq!(unsafe { (*result).status }, MLN_STATUS_OK);
            probe.observed.send(probe.released_wakes.load(Ordering::SeqCst)).unwrap();
        }

        let runtime = create();
        let map = create_map(runtime, &options(1.0));
        let (tx, rx) = mpsc::channel();
        let probe: &'static Probe =
            Box::leak(Box::new(Probe { host: Host::default(), released_wakes: AtomicUsize::new(0), observed: tx }));
        let probe_ptr = core::ptr::from_ref(probe).cast_mut().cast::<c_void>();
        let wake = mln_wake {
            callback: Some(wake_nop),
            user_data: probe_ptr,
            release_user_data: Some(release_wake),
            queue: 0,
        };
        let driver_wake = mln_wake { callback: Some(wake_driver), ..wake };
        let opts = mln_render_attach_options {
            driver: MLN_RENDER_DRIVER_CALLER_GRAPHICS_THREAD,
            frame_wake: wake,
            redraw_wake: wake,
            driver_work_wake: driver_wake,
            ..attach_options()
        };
        // SAFETY: local options.
        let request = unsafe { super::super::attach_options(&raw const opts) }.unwrap();
        let target = RenderTarget::Offscreen { size: Size::new(16, 16), device: None };
        attach(
            map,
            &map::resolve(map).unwrap(),
            target,
            request,
            ::mln_runtime::Reply::callback(move |_| probe.host.tell(|told| told.attached = true)),
        )
        .unwrap();
        probe.host.service_until_attached(map);

        let completion = mln_completion {
            size: size_of::<mln_completion>() as u32,
            callback: Some(on_release),
            user_data: probe_ptr,
            release_user_data: None,
            queue: 0,
        };
        // SAFETY: local arguments.
        assert_eq!(unsafe { mln_map_release(map, &raw const completion, NO_DIAGNOSTIC) }, MLN_STATUS_OK);
        assert_eq!(service(map), MLN_STATUS_OK);
        assert_eq!(rx.recv().unwrap(), 3, "all three wakes must release before the release callback runs");
        release(runtime);
    }

    #[test]
    fn non_binary_scale_factor_preserves_f64_precision_across_snapshots_and_frames() {
        use crate::acquired_frame::{
            mln_acquired_frame_get_info, mln_acquired_frame_get_result, mln_map_acquire_frame,
        };
        use crate::generated::types::{
            MLN_RENDER_TARGET_KIND_EXPORTED_RING, mln_acquired_frame_info, mln_dma_buf_format,
            mln_exported_ring_target, mln_gpu_device_capabilities, mln_gpu_device_options, mln_logical_size,
            mln_map_snapshot, mln_render_target, mln_render_target_data,
        };
        use crate::gpu_device::{mln_gpu_device_create, mln_gpu_device_get_capabilities};
        use crate::map::mln_map_get_snapshot;

        let scale = 1.1_f64;
        assert_ne!(scale, f64::from(scale as f32));

        let runtime = create();
        let map = create_map(runtime, &options(scale));

        let mut map_snap = sized::<mln_map_snapshot>();
        // SAFETY: local output.
        assert_eq!(unsafe { mln_map_get_snapshot(map, &raw mut map_snap, NO_DIAGNOSTIC) }, MLN_STATUS_OK);
        assert_eq!(map_snap.view.extent.scale_factor, scale);

        // Attach an exported ring when the default GPU supports one (covers
        // `mln_acquired_frame_get_info` too), falling back to offscreen.
        let device_options = sized::<mln_gpu_device_options>();
        let mut device = 0;
        let mut exported = false;
        let mut export_kinds = 0;
        // SAFETY: local arguments.
        if unsafe { mln_gpu_device_create(&raw const device_options, &raw mut device, NO_DIAGNOSTIC) } == MLN_STATUS_OK
        {
            let mut caps = sized::<mln_gpu_device_capabilities>();
            // SAFETY: local arguments.
            if unsafe { mln_gpu_device_get_capabilities(device, &raw mut caps, NO_DIAGNOSTIC) } == MLN_STATUS_OK
                && caps.export_kinds != 0
            {
                exported = true;
                export_kinds = caps.export_kinds;
            } else {
                crate::base::tests::dispose(device);
                device = 0;
            }
        }
        let dma_buf_formats = [mln_dma_buf_format { fourcc: u32::from_le_bytes(*b"AB24"), modifier: 0 }];
        let target = if exported {
            mln_render_target {
                kind: MLN_RENDER_TARGET_KIND_EXPORTED_RING,
                data: mln_render_target_data {
                    exported_ring: mln_exported_ring_target {
                        logical_size: mln_logical_size { width: 16, height: 16 },
                        texture_count: 2,
                        export_kinds,
                        dma_buf_formats: dma_buf_formats.as_ptr(),
                        dma_buf_format_count: dma_buf_formats.len(),
                        android_hardware_buffer_usage: 0,
                    },
                },
                ..sized()
            }
        } else {
            offscreen_target(16, 16)
        };
        let (attached, attach_opts) = (Waiter::new(), attach_options());
        // SAFETY: local arguments.
        let status = unsafe {
            mln_map_attach_target(
                map,
                &raw const target,
                device,
                &raw const attach_opts,
                &raw const attached.descriptor,
                NO_DIAGNOSTIC,
            )
        };
        if device != 0 {
            crate::base::tests::dispose(device);
        }
        assert_eq!((status, attached.status()), (MLN_STATUS_OK, MLN_STATUS_OK));

        let render_snap = snapshot(map).unwrap();
        assert_eq!(render_snap.extent.scale_factor, scale);

        assert_eq!(demand(map, MLN_FRAME_DEMAND_FORCE, 1), MLN_STATUS_OK);
        let result = wait_for_result(map);
        assert_eq!(result.disposition, MLN_RENDER_RESULT_RENDERED);
        assert_eq!(result.view.extent.scale_factor, scale);

        if exported {
            let mut frame = 0;
            // SAFETY: local output.
            assert_eq!(unsafe { mln_map_acquire_frame(map, &raw mut frame, NO_DIAGNOSTIC) }, MLN_STATUS_OK);
            assert_ne!(frame, handles::NULL);
            let mut info = sized::<mln_acquired_frame_info>();
            // SAFETY: local output.
            assert_eq!(unsafe { mln_acquired_frame_get_info(frame, &raw mut info, NO_DIAGNOSTIC) }, MLN_STATUS_OK);
            assert_eq!(info.scale_factor, scale);
            let mut frame_res = sized::<mln_render_frame_result>();
            // SAFETY: local output.
            assert_eq!(
                unsafe { mln_acquired_frame_get_result(frame, &raw mut frame_res, NO_DIAGNOSTIC) },
                MLN_STATUS_OK
            );
            assert_eq!(frame_res.view.extent.scale_factor, scale);
            crate::base::tests::dispose(frame);
        }
        release_map(map);
        release(runtime);
    }
}
