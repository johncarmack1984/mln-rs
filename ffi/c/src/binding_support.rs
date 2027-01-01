//! `binding_support.h`: what the bindings of maplibre-native-ffi use to tie a
//! handle's life to a host runtime's garbage collector, and to wake a Dart
//! isolate.

use core::ffi::c_void;

use crate::error::Error;
use crate::generated::types::{mln_diagnostic, mln_status, mln_wake};
use crate::handles;

/// A finalizer token: the owned handle that a host's finalizer disposes of.
struct OwnerToken {
    handle: u64,
}

/// `mln_binding_owner_token_create()`. The allocation can't fail: running out
/// of memory aborts the process.
#[unsafe(no_mangle)]
pub(crate) extern "C" fn mln_binding_owner_token_create(handle: u64) -> *mut c_void {
    Box::into_raw(Box::new(OwnerToken { handle })).cast()
}

/// `mln_binding_owner_token_destroy()`.
///
/// # Safety
///
/// `token` is null, or a token from [`mln_binding_owner_token_create`] that
/// wasn't destroyed or finalized.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_binding_owner_token_destroy(token: *mut c_void) {
    // SAFETY: the caller's contract.
    let token = unsafe { take(token) };
    crate::export::catch_and_log(|| drop(token));
}

/// `mln_binding_owner_finalize()`.
///
/// # Safety
///
/// As for [`mln_binding_owner_token_destroy`].
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_binding_owner_finalize(token: *mut c_void) {
    // SAFETY: the caller's contract.
    let Some(token) = (unsafe { take(token) }) else { return };
    let mut disposed = Ok(());
    // A host's finalizers can run while the process exits, after the host's
    // graphics objects are gone, so a map keeps its attached target's
    // graphics objects.
    crate::export::catch_and_log(|| disposed = crate::base::dispose(token.handle, true));
    if let Err(error) = disposed {
        crate::platform_log::write_error(
            "mln_c",
            &format!(
                "owner finalization failed: handle={} status={} error={}",
                token.handle,
                crate::error::error_status(&error),
                error.message()
            ),
        );
    }
}

/// The token behind `token`, which the caller owns from here on.
///
/// # Safety
///
/// As for [`mln_binding_owner_token_destroy`].
unsafe fn take(token: *mut c_void) -> Option<Box<OwnerToken>> {
    // SAFETY: the caller's contract: a non-null token came from
    // `Box::into_raw` in `mln_binding_owner_token_create`.
    (!token.is_null()).then(|| unsafe { Box::from_raw(token.cast::<OwnerToken>()) })
}

/// The integer message of Dart's native API, version 2: a `Dart_CObject` of
/// type `Dart_CObject_kInt64`. The union's size is the whole value union's,
/// whose largest member is five words.
#[repr(C)]
struct DartIntegerMessage {
    kind: i32,
    value: DartValue,
}

#[repr(C)]
#[derive(Clone, Copy)]
union DartValue {
    as_int64: i64,
    _reserved: [usize; 5],
}

/// `Dart_CObject_kInt64`.
const DART_INT64: i32 = 3;

/// `Dart_PostCObject`: posts a message to a port, and returns whether the
/// port took it.
type DartPost = unsafe extern "C" fn(port: i64, message: *mut DartIntegerMessage) -> bool;

/// A Dart wake's user data: where it posts.
struct DartPort {
    post: DartPost,
    port: i64,
}

impl DartPort {
    fn notify(&self, value: i64) {
        let mut message = DartIntegerMessage { kind: DART_INT64, value: DartValue { as_int64: value } };
        // SAFETY: `post` is `NativeApi.postCObject`, which the creator passed
        // and which lives as long as the process, and the message is a valid
        // integer message for the call. A closed port only drops it.
        let _ = unsafe { (self.post)(self.port, &raw mut message) };
    }
}

/// The wake's callback: posts 0.
unsafe extern "C" fn dart_wake(user_data: *mut c_void) {
    crate::export::catch_and_log(|| {
        if user_data.is_null() {
            return;
        }
        // SAFETY: the wake's user data, a live `DartPort` until its release.
        unsafe { &*user_data.cast::<DartPort>() }.notify(0);
    });
}

/// The wake's release: posts 1, then frees the user data.
unsafe extern "C" fn dart_wake_release(user_data: *mut c_void) {
    crate::export::catch_and_log(|| {
        if user_data.is_null() {
            return;
        }
        // SAFETY: the wake's user data, which `mln_binding_dart_wake_create`
        // made with `Box::into_raw` and which the library releases once.
        let port = unsafe { Box::from_raw(user_data.cast::<DartPort>()) };
        port.notify(1);
    });
}

/// `mln_binding_dart_wake_create()`.
///
/// # Safety
///
/// `post_cobject` is null or Dart's `NativeApi.postCObject`, and each other
/// pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_binding_dart_wake_create(
    post_cobject: *mut c_void,
    port: i64,
    out_wake: *mut mln_wake,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, non_null(post_cobject, out_wake), {
        if port == 0 {
            return Err(Error::invalid_argument("port must not be zero"));
        }
        // SAFETY: the caller's contract: a non-null `post_cobject` is the
        // address of a function of `DartPost`'s signature.
        let post = unsafe { core::mem::transmute::<*mut c_void, DartPost>(post_cobject) };
        let user_data = Box::into_raw(Box::new(DartPort { post, port }));
        let wake = mln_wake {
            callback: Some(dart_wake),
            user_data: user_data.cast(),
            release_user_data: Some(dart_wake_release),
            queue: handles::NULL,
        };
        // SAFETY: the caller's contract.
        unsafe { out_wake.write(wake) };
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::acquired_frame::{mln_acquired_frame_get_result, mln_map_acquire_frame};
    use crate::generated::types::{
        MLN_FRAME_DEMAND_FORCE, MLN_RENDER_RESULT_RENDERED, MLN_RENDER_TARGET_KIND_EXPORTED_RING,
        MLN_STATUS_INVALID_STATE, MLN_STATUS_OK, mln_acquired_frame, mln_dma_buf_format, mln_exported_ring_target,
        mln_gpu_device_capabilities, mln_gpu_device_options, mln_logical_size, mln_map, mln_render_frame_result,
        mln_render_target, mln_render_target_data, mln_runtime,
    };
    use crate::gpu_device::{mln_gpu_device_create, mln_gpu_device_get_capabilities};
    use crate::map::tests::{create_map, options, release_map};
    use crate::render_session::tests::{attach_options, demand, rendered_map, sized, snapshot, wait_for_result};
    use crate::render_target::mln_map_attach_target;
    use crate::runtime::tests::{Waiter, create, release};

    const NO_DIAGNOSTIC: *mut mln_diagnostic = core::ptr::null_mut();

    /// A map with an exported ring and one acquired frame, or `None` when the
    /// default GPU device exports no ring image kind on this machine.
    fn acquired_exported_frame() -> Option<(mln_runtime, mln_map, mln_acquired_frame)> {
        let device_options = sized::<mln_gpu_device_options>();
        let mut device = 0;
        // SAFETY: local arguments.
        if unsafe { mln_gpu_device_create(&raw const device_options, &raw mut device, NO_DIAGNOSTIC) } != MLN_STATUS_OK
        {
            return None;
        }
        let mut capabilities = sized::<mln_gpu_device_capabilities>();
        // SAFETY: local arguments.
        let status = unsafe { mln_gpu_device_get_capabilities(device, &raw mut capabilities, NO_DIAGNOSTIC) };
        assert_eq!(status, MLN_STATUS_OK);
        if capabilities.export_kinds == 0 {
            crate::base::tests::dispose(device);
            return None;
        }
        let runtime = create();
        let map = create_map(runtime, &options(1.0));
        let dma_buf_formats = [mln_dma_buf_format { fourcc: u32::from_le_bytes(*b"AB24"), modifier: 0 }];
        let ring = mln_exported_ring_target {
            logical_size: mln_logical_size { width: 16, height: 16 },
            texture_count: 2,
            export_kinds: capabilities.export_kinds,
            dma_buf_formats: dma_buf_formats.as_ptr(),
            dma_buf_format_count: dma_buf_formats.len(),
            android_hardware_buffer_usage: 0,
        };
        let target = mln_render_target {
            kind: MLN_RENDER_TARGET_KIND_EXPORTED_RING,
            data: mln_render_target_data { exported_ring: ring },
            ..sized()
        };
        let (attached, attach) = (Waiter::new(), attach_options());
        // SAFETY: local arguments.
        let status = unsafe {
            mln_map_attach_target(
                map,
                &raw const target,
                device,
                &raw const attach,
                &raw const attached.descriptor,
                NO_DIAGNOSTIC,
            )
        };
        crate::base::tests::dispose(device);
        assert_eq!((status, attached.status()), (MLN_STATUS_OK, MLN_STATUS_OK));
        assert_eq!(demand(map, MLN_FRAME_DEMAND_FORCE, 1), MLN_STATUS_OK);
        assert_eq!(wait_for_result(map).disposition, MLN_RENDER_RESULT_RENDERED);
        let mut frame = 0;
        // SAFETY: local output.
        assert_eq!(unsafe { mln_map_acquire_frame(map, &raw mut frame, NO_DIAGNOSTIC) }, MLN_STATUS_OK);
        assert_ne!(frame, handles::NULL);
        Some((runtime, map, frame))
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn the_integer_message_has_dart_s_layout() {
        assert_eq!(core::mem::offset_of!(DartIntegerMessage, value), 8);
        assert_eq!(size_of::<DartIntegerMessage>(), 48);
    }

    #[test]
    fn a_finalized_map_is_released_and_frees_its_runtime() {
        let (runtime, map) = rendered_map();
        // SAFETY: a token from `mln_binding_owner_token_create`, used once.
        unsafe { mln_binding_owner_finalize(mln_binding_owner_token_create(map)) };
        assert_eq!(snapshot(map).unwrap_err(), MLN_STATUS_INVALID_STATE);
        release(runtime);
    }

    #[test]
    fn a_finalized_acquired_frame_is_discarded_before_or_after_its_map() {
        for map_first in [false, true] {
            let Some((runtime, map, frame)) = acquired_exported_frame() else {
                return;
            };
            assert_eq!(snapshot(map).unwrap().acquired_frame_count, 1);
            if map_first {
                // SAFETY: a token from `mln_binding_owner_token_create`, used once.
                unsafe { mln_binding_owner_finalize(mln_binding_owner_token_create(map)) };
                assert_eq!(snapshot(map).unwrap_err(), MLN_STATUS_INVALID_STATE);
            }
            // SAFETY: a token from `mln_binding_owner_token_create`, used once.
            unsafe { mln_binding_owner_finalize(mln_binding_owner_token_create(frame)) };
            let mut result = sized::<mln_render_frame_result>();
            // SAFETY: local output; `frame` was discarded and retired.
            assert_eq!(
                unsafe { mln_acquired_frame_get_result(frame, &raw mut result, NO_DIAGNOSTIC) },
                MLN_STATUS_INVALID_STATE
            );
            if !map_first {
                assert_eq!(snapshot(map).unwrap().acquired_frame_count, 0);
                release_map(map);
            }
            release(runtime);
        }
    }
}
