//! `platform/android.h`: the library's setup in an Android app, and the
//! Android windows that window targets present to.

use core::ffi::c_void;

#[cfg(target_os = "android")]
pub(crate) use window::Window;

use crate::error::Error;
use crate::generated::types::{mln_diagnostic, mln_status};

/// `mln_android_init()`: what the library needs of the app is the Java VM,
/// whose `HttpURLConnection` fetches HTTP(S) and whose `android.icu` formats
/// numbers and compares strings for the locale-sensitive expressions, the
/// context's assets, which `asset://` URLs load when the runtime has no asset
/// path, and the app's languages, which the system fonts are looked up for.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_android_init(
    jni_env: *mut c_void,
    context: *mut c_void,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        if jni_env.is_null() || context.is_null() {
            return Err(Error::invalid_argument("jni_env and context must not be null"));
        }
        #[cfg(target_os = "android")]
        {
            // SAFETY: the caller's contract.
            unsafe { mln_engine::text::system_fonts::android::init(jni_env) };
            // SAFETY: the caller's contract.
            unsafe { mln_engine::storage::android::init(jni_env, context) }.map_err(Error::from)
        }
        #[cfg(not(target_os = "android"))]
        Err(Error::new(mln_style::error::ErrorKind::Unsupported, "Android initialization is not supported"))
    })
}

#[cfg(test)]
#[cfg(not(target_os = "android"))]
mod init_tests {
    use super::*;
    use crate::diagnostic::tests::{diagnostic, message};
    use crate::generated::types::{MLN_STATUS_INVALID_ARGUMENT, MLN_STATUS_UNSUPPORTED};

    #[test]
    fn android_initialization_needs_its_arguments_and_android() {
        let mut sentinel = 0u8;
        let sentinel: *mut c_void = (&raw mut sentinel).cast();
        for (jni_env, context) in [(core::ptr::null_mut(), sentinel), (sentinel, core::ptr::null_mut())] {
            let mut out = diagnostic();
            // SAFETY: null or local pointers, which the call checks before
            // it would use them, and a local diagnostic.
            assert_eq!(unsafe { mln_android_init(jni_env, context, &raw mut *out) }, MLN_STATUS_INVALID_ARGUMENT);
            assert_eq!(message(&out), "jni_env and context must not be null");
        }
        let mut out = diagnostic();
        // SAFETY: as above; no platform but Android reads them.
        assert_eq!(unsafe { mln_android_init(sentinel, sentinel, &raw mut *out) }, MLN_STATUS_UNSUPPORTED);
        assert_eq!(message(&out), "Android initialization is not supported");
    }
}

#[cfg(target_os = "android")]
mod window {
    use core::ffi::c_void;
    use core::ptr::NonNull;

    use raw_window_handle::{
        AndroidNdkWindowHandle, DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, RawWindowHandle,
        WindowHandle,
    };

    #[link(name = "android")]
    unsafe extern "C" {
        fn ANativeWindow_acquire(window: *mut c_void);
        fn ANativeWindow_release(window: *mut c_void);
    }

    /// A reference of the session's own to a host's `ANativeWindow`, which
    /// keeps the window alive until the session lets go of its target.
    pub(crate) struct Window(NonNull<c_void>);

    // SAFETY: an `ANativeWindow`'s references may be taken and released on
    // any thread, and the backends present to it from the session's.
    unsafe impl Send for Window {}
    // SAFETY: as for `Send`; nothing here changes the window.
    unsafe impl Sync for Window {}

    impl Window {
        /// Takes a reference to `window`.
        ///
        /// # Safety
        ///
        /// `window` is a live `ANativeWindow*`.
        pub(crate) unsafe fn acquire(window: NonNull<c_void>) -> Window {
            // SAFETY: the caller's contract.
            unsafe { ANativeWindow_acquire(window.as_ptr()) };
            Window(window)
        }
    }

    impl Drop for Window {
        fn drop(&mut self) {
            // SAFETY: the reference is this one's.
            unsafe { ANativeWindow_release(self.0.as_ptr()) };
        }
    }

    impl HasWindowHandle for Window {
        fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
            let handle = RawWindowHandle::AndroidNdk(AndroidNdkWindowHandle::new(self.0));
            // SAFETY: the reference keeps the window alive.
            Ok(unsafe { WindowHandle::borrow_raw(handle) })
        }
    }

    impl HasDisplayHandle for Window {
        fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
            Ok(DisplayHandle::android())
        }
    }
}

// Windows and hardware buffers made without Java: an `AImageReader`'s
// window, whose images the tests read back, and the hardware buffers of
// exported rings, which they lock.
#[cfg(test)]
#[cfg(target_os = "android")]
mod tests {
    use core::ffi::{c_int, c_void};

    use parking_lot::{Condvar, Mutex};

    use crate::acquired_frame::{
        mln_acquired_frame_get_producer_sync, mln_acquired_frame_release, mln_map_acquire_frame, texture_of,
    };
    use crate::generated::types::{
        MLN_ACQUIRED_FRAME_TEXTURE_KIND_ANDROID_HARDWARE_BUFFER, MLN_ACQUIRED_FRAME_TEXTURE_KIND_DMA_BUF,
        MLN_FRAME_DEMAND_FORCE, MLN_GPU_DEVICE_OPTION_BACKEND, MLN_GPU_EXPORT_KIND_ANDROID_HARDWARE_BUFFER,
        MLN_GPU_EXPORT_KIND_FLAG_ANDROID_HARDWARE_BUFFER, MLN_GPU_SYNC_CPU_COMPLETE,
        MLN_GPU_SYNC_KIND_FLAG_CPU_COMPLETE, MLN_GPU_SYNC_KIND_FLAG_SYNC_FD, MLN_GPU_SYNC_SYNC_FD,
        MLN_RENDER_BACKEND_OPEN_GL, MLN_RENDER_BACKEND_VULKAN, MLN_RENDER_CAPABILITY_FRAME_ACQUISITION,
        MLN_RENDER_CAPABILITY_PRESENTATION, MLN_RENDER_RESULT_RENDERED, MLN_RENDER_RESULT_TARGET_NOT_READY,
        MLN_RENDER_TARGET_KIND_ANDROID_WINDOW, MLN_RENDER_TARGET_KIND_EXPORTED_RING,
        MLN_RENDER_TARGET_KIND_FLAG_ANDROID_WINDOW, MLN_STATUS_INVALID_STATE, MLN_STATUS_OK, MLN_STATUS_UNSUPPORTED,
        mln_android_window_target, mln_completion_result, mln_exported_ring_target, mln_frame_pacing_options,
        mln_gpu_device, mln_gpu_device_capabilities, mln_gpu_device_options, mln_gpu_sync, mln_logical_extent,
        mln_logical_size, mln_map, mln_render_capabilities, mln_render_frame_batch_view, mln_render_frame_result,
        mln_render_target, mln_render_target_data, mln_status,
    };
    use crate::gpu_device::{mln_gpu_device_create, mln_gpu_device_get_capabilities};
    use crate::map::tests::{create_map, options, release_map, style_text};
    use crate::map::{mln_map_resize, mln_map_set_style};
    use crate::render_session::tests::{
        attach_options, demand, detach_target, frame_wakes, sized, wait_for_frame_wake, wait_for_result,
    };
    use crate::render_session::{
        mln_map_drain_frame_results, mln_map_get_render_capabilities, mln_map_set_frame_pacing,
    };
    use crate::render_target::{mln_map_attach_target, mln_map_set_target};
    use crate::runtime::tests::{Waiter, channel_completion, create, release};

    #[link(name = "mediandk")]
    unsafe extern "C" {
        fn AImageReader_newWithUsage(
            width: i32,
            height: i32,
            format: i32,
            usage: u64,
            max_images: i32,
            reader: *mut *mut c_void,
        ) -> c_int;
        fn AImageReader_getWindow(reader: *mut c_void, window: *mut *mut c_void) -> c_int;
        fn AImageReader_setImageListener(reader: *mut c_void, listener: *const ImageListener) -> c_int;
        fn AImageReader_acquireLatestImage(reader: *mut c_void, image: *mut *mut c_void) -> c_int;
        fn AImageReader_delete(reader: *mut c_void);
        fn AImage_getWidth(image: *const c_void, width: *mut i32) -> c_int;
        fn AImage_getHeight(image: *const c_void, height: *mut i32) -> c_int;
        fn AImage_getPlaneData(image: *const c_void, plane: i32, data: *mut *mut u8, length: *mut c_int) -> c_int;
        fn AImage_getPlaneRowStride(image: *const c_void, plane: i32, stride: *mut i32) -> c_int;
        fn AImage_delete(image: *mut c_void);
    }

    /// `AHardwareBuffer_Desc`.
    #[repr(C)]
    #[derive(Default)]
    struct Desc {
        width: u32,
        height: u32,
        layers: u32,
        format: u32,
        usage: u64,
        stride: u32,
        rfu0: u32,
        rfu1: u64,
    }

    #[link(name = "nativewindow")]
    unsafe extern "C" {
        fn AHardwareBuffer_describe(buffer: *const c_void, desc: *mut Desc);
        fn AHardwareBuffer_lock(
            buffer: *mut c_void,
            usage: u64,
            fence: c_int,
            rect: *const c_void,
            address: *mut *mut c_void,
        ) -> c_int;
        fn AHardwareBuffer_unlock(buffer: *mut c_void, fence: *mut c_int) -> c_int;
    }

    const RED: [u8; 4] = [255, 0, 0, 255];
    /// `AIMAGE_FORMAT_RGBA_8888`.
    const RGBA_8888: i32 = 1;
    /// `AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN`.
    const CPU_READ_OFTEN: u64 = 3;
    /// `AHARDWAREBUFFER_USAGE_COMPOSER_OVERLAY`.
    const COMPOSER_OVERLAY: u64 = 1 << 11;
    /// `MLN_FRAME_DEMAND_TOKEN_PACED`.
    const PACED_TOKEN: u64 = u64::MAX - 1;
    const NO_DIAGNOSTIC: *mut crate::generated::types::mln_diagnostic = core::ptr::null_mut();

    /// `AImageReader_ImageListener`.
    #[repr(C)]
    struct ImageListener {
        context: *mut c_void,
        on_image_available: unsafe extern "C" fn(context: *mut c_void, reader: *mut c_void),
    }

    /// How many images a reader's window presented.
    #[derive(Default)]
    struct Images {
        count: Mutex<u64>,
        arrived: Condvar,
    }

    unsafe extern "C" fn count_image(context: *mut c_void, _reader: *mut c_void) {
        // SAFETY: the reader's `Images`, which outlive its listener.
        let images = unsafe { &*context.cast::<Images>() };
        *images.count.lock() += 1;
        images.arrived.notify_all();
    }

    /// An image reader, whose window a session presents to, and which reads
    /// back what it presented.
    struct Reader {
        reader: *mut c_void,
        /// The images that the reader's listener counts, on the reader's
        /// own thread.
        images: Box<Images>,
    }

    impl Reader {
        fn new(width: i32, height: i32) -> Reader {
            let mut reader = core::ptr::null_mut();
            // SAFETY: a local output.
            let status =
                unsafe { AImageReader_newWithUsage(width, height, RGBA_8888, CPU_READ_OFTEN, 4, &raw mut reader) };
            assert_eq!(status, 0, "an image reader");
            let images = Box::<Images>::default();
            let listener = ImageListener {
                context: core::ptr::from_ref(&*images).cast_mut().cast(),
                on_image_available: count_image,
            };
            // SAFETY: the live reader, and a listener that it copies, whose
            // context the reader outlives.
            assert_eq!(unsafe { AImageReader_setImageListener(reader, &raw const listener) }, 0);
            Reader { reader, images }
        }

        /// The reader's window, which it keeps.
        fn window(&self) -> *mut c_void {
            let mut window = core::ptr::null_mut();
            // SAFETY: the live reader and a local output.
            assert_eq!(unsafe { AImageReader_getWindow(self.reader, &raw mut window) }, 0);
            window
        }

        /// The size and center pixel of the latest image that the window
        /// presented, once it presented one.
        fn center(&self) -> (i32, i32, [u8; 4]) {
            let mut image = core::ptr::null_mut();
            loop {
                let seen = *self.images.count.lock();
                // SAFETY: the live reader and a local output.
                if unsafe { AImageReader_acquireLatestImage(self.reader, &raw mut image) } == 0 {
                    break;
                }
                let mut count = self.images.count.lock();
                while *count == seen {
                    self.images.arrived.wait(&mut count);
                }
            }
            // SAFETY: the reader's image, deleted below, whose one plane has
            // `stride` bytes a row.
            unsafe {
                let (mut width, mut height, mut stride, mut length) = (0, 0, 0, 0);
                let mut data = core::ptr::null_mut();
                AImage_getWidth(image, &raw mut width);
                AImage_getHeight(image, &raw mut height);
                AImage_getPlaneRowStride(image, 0, &raw mut stride);
                assert_eq!(AImage_getPlaneData(image, 0, &raw mut data, &raw mut length), 0);
                let offset = (height / 2 * stride + width / 2 * 4) as usize;
                let mut pixel = [0u8; 4];
                core::ptr::copy_nonoverlapping(data.add(offset), pixel.as_mut_ptr(), 4);
                AImage_delete(image);
                (width, height, pixel)
            }
        }
    }

    impl Drop for Reader {
        fn drop(&mut self) {
            // SAFETY: the reader is this one's, and its listener ends with
            // it, before its `Images` drop.
            unsafe { AImageReader_delete(self.reader) };
        }
    }

    fn window_target(window: *mut c_void, width: u32, height: u32) -> mln_render_target {
        let logical_size = mln_logical_size { width, height };
        let data = mln_render_target_data { android_window: mln_android_window_target { logical_size, window } };
        mln_render_target { kind: MLN_RENDER_TARGET_KIND_ANDROID_WINDOW, data, ..sized() }
    }

    fn red_map(runtime: crate::generated::types::mln_runtime) -> mln_map {
        let map = create_map(runtime, &options(1.0));
        let styled = Waiter::new();
        let style = r#"{"version":8,"sources":{},"layers":[{"id":"bg","type":"background","paint":{"background-color":"red"}}]}"#;
        // SAFETY: local arguments.
        unsafe { mln_map_set_style(map, &style_text(style), &raw const styled.descriptor, NO_DIAGNOSTIC) };
        assert_eq!(styled.status(), MLN_STATUS_OK);
        map
    }

    fn attach(map: mln_map, target: &mln_render_target, device: mln_gpu_device, producer: u32) {
        let options =
            crate::generated::types::mln_render_attach_options { producer_sync_kinds: producer, ..attach_options() };
        let attached = Waiter::new();
        // SAFETY: local arguments.
        let status = unsafe {
            mln_map_attach_target(
                map,
                target,
                device,
                &raw const options,
                &raw const attached.descriptor,
                NO_DIAGNOSTIC,
            )
        };
        assert_eq!((status, attached.status()), (MLN_STATUS_OK, MLN_STATUS_OK));
    }

    fn capabilities(map: mln_map) -> mln_render_capabilities {
        let mut capabilities = sized::<mln_render_capabilities>();
        // SAFETY: local capabilities.
        let status = unsafe { mln_map_get_render_capabilities(map, &raw mut capabilities, NO_DIAGNOSTIC) };
        assert_eq!(status, MLN_STATUS_OK);
        capabilities
    }

    /// A library device of `backend` that presents to Android windows.
    fn device(backend: u32) -> mln_gpu_device {
        let options = mln_gpu_device_options { fields: MLN_GPU_DEVICE_OPTION_BACKEND, backend, ..sized() };
        let mut device = 0;
        // SAFETY: local arguments.
        assert_eq!(unsafe { mln_gpu_device_create(&raw const options, &raw mut device, NO_DIAGNOSTIC) }, MLN_STATUS_OK);
        let mut capabilities = sized::<mln_gpu_device_capabilities>();
        // SAFETY: local arguments.
        unsafe { mln_gpu_device_get_capabilities(device, &raw mut capabilities, NO_DIAGNOSTIC) };
        assert_ne!(capabilities.target_kinds & MLN_RENDER_TARGET_KIND_FLAG_ANDROID_WINDOW, 0, "backend {backend}");
        device
    }

    fn rendered(map: mln_map, token: u64) {
        assert_eq!(demand(map, MLN_FRAME_DEMAND_FORCE, token), MLN_STATUS_OK);
        assert_eq!(wait_for_result(map).disposition, MLN_RENDER_RESULT_RENDERED);
    }

    // A window target presents to an `ANativeWindow`, moves to another, and
    // outlives the windows that the platform destroys, on a Vulkan and an
    // OpenGL device and on the device that the map makes.
    #[test]
    fn an_android_window_target_presents_moves_and_outlives_its_window() {
        let runtime = create();
        let map = red_map(runtime);
        let devices = [device(MLN_RENDER_BACKEND_VULKAN), device(MLN_RENDER_BACKEND_OPEN_GL), 0];
        for device in devices {
            let first = Reader::new(64, 48);
            attach(map, &window_target(first.window(), 64, 48), device, 0);
            assert_eq!(capabilities(map).flags, MLN_RENDER_CAPABILITY_PRESENTATION);
            rendered(map, 1);
            assert_eq!(first.center(), (64, 48, RED), "device {device}");

            // The map holds its own reference, so the window that it moves to
            // may go away once the call returns.
            let second = Reader::new(80, 40);
            let moved = Waiter::new();
            // SAFETY: local arguments.
            let status = unsafe {
                mln_map_set_target(
                    map,
                    &window_target(second.window(), 80, 40),
                    &raw const moved.descriptor,
                    NO_DIAGNOSTIC,
                )
            };
            assert_eq!((status, moved.status()), (MLN_STATUS_OK, MLN_STATUS_OK));
            rendered(map, 2);
            assert_eq!(second.center(), (80, 40, RED), "device {device}");

            // The platform destroys the window: its frames go nowhere, and
            // the map lets go of it.
            drop(second);
            assert_eq!(demand(map, MLN_FRAME_DEMAND_FORCE, 3), MLN_STATUS_OK);
            let disposition = wait_for_result(map).disposition;
            assert!(
                matches!(disposition, MLN_RENDER_RESULT_RENDERED | MLN_RENDER_RESULT_TARGET_NOT_READY),
                "device {device}: {disposition}"
            );
            let released = Waiter::new();
            // SAFETY: a local completion.
            let status = unsafe {
                crate::render_session::mln_map_release_target(map, &raw const released.descriptor, NO_DIAGNOSTIC)
            };
            assert_eq!((status, released.status()), (MLN_STATUS_OK, MLN_STATUS_OK));
            detach_target(map);
        }
        for device in devices {
            crate::base::tests::dispose(device);
        }
        release_map(map);
        release(runtime);
    }

    // A window target that replaces a detached target fails without using the
    // window, which a call that fails needn't name.
    #[test]
    fn a_detached_targets_set_target_leaves_the_window_alone() {
        let runtime = create();
        let map = red_map(runtime);
        let reader = Reader::new(64, 48);
        attach(map, &window_target(reader.window(), 64, 48), 0, 0);
        detach_target(map);
        let not_a_window = core::ptr::NonNull::<c_void>::dangling().as_ptr();
        // SAFETY: local arguments; the window is never read.
        let status =
            unsafe { mln_map_set_target(map, &window_target(not_a_window, 64, 48), core::ptr::null(), NO_DIAGNOSTIC) };
        assert_eq!(status, MLN_STATUS_INVALID_STATE);
        release_map(map);
        release(runtime);
    }

    /// Waits for a frame's producer sync file, if it has one.
    fn wait_for_producer(sync: &mln_gpu_sync) {
        if sync.kind != MLN_GPU_SYNC_SYNC_FD || (sync.handle as i64) < 0 {
            return;
        }
        let mut waiting = libc::pollfd { fd: sync.handle as i32, events: libc::POLLIN, revents: 0 };
        // SAFETY: a poll of the frame's live sync file.
        assert_eq!(unsafe { libc::poll(&raw mut waiting, 1, 10_000) }, 1, "the frame's sync file signals");
    }

    /// Acquires the map's frame, checks that its hardware buffer is red and of
    /// the host's usage, and returns it and its slot.
    fn read_frame(
        map: mln_map,
        capabilities: &mln_render_capabilities,
    ) -> (crate::generated::types::mln_acquired_frame, u32) {
        let mut frame = 0;
        // SAFETY: a local output.
        assert_eq!(unsafe { mln_map_acquire_frame(map, &raw mut frame, NO_DIAGNOSTIC) }, MLN_STATUS_OK);
        let buffer = texture_of(frame, MLN_ACQUIRED_FRAME_TEXTURE_KIND_ANDROID_HARDWARE_BUFFER).unwrap();
        // SAFETY: the variant that the kind names.
        let buffer = unsafe { buffer.android_hardware_buffer };
        let info = crate::acquired_frame::frame_info(frame);
        assert_eq!((info.width, info.height, info.scale_factor), (64, 48, 1.0));
        assert_eq!(texture_of(frame, MLN_ACQUIRED_FRAME_TEXTURE_KIND_DMA_BUF).err(), Some(MLN_STATUS_UNSUPPORTED));
        let mut sync = sized::<mln_gpu_sync>();
        // SAFETY: a local output.
        assert_eq!(unsafe { mln_acquired_frame_get_producer_sync(frame, &raw mut sync, NO_DIAGNOSTIC) }, MLN_STATUS_OK);
        assert_eq!(sync.kind, capabilities.producer_sync_kind);
        wait_for_producer(&sync);
        let mut desc = Desc::default();
        // SAFETY: the frame's live buffer, locked around the read.
        let center = unsafe {
            AHardwareBuffer_describe(buffer.buffer, &raw mut desc);
            assert_eq!((desc.width, desc.height, desc.layers, desc.format), (64, 48, 1, 1));
            assert_eq!(desc.usage & CPU_READ_OFTEN, CPU_READ_OFTEN);
            let mut data = core::ptr::null_mut();
            assert_eq!(AHardwareBuffer_lock(buffer.buffer, CPU_READ_OFTEN, -1, core::ptr::null(), &raw mut data), 0);
            let offset = (24 * desc.stride as usize + 32) * 4;
            let mut pixel = [0u8; 4];
            core::ptr::copy_nonoverlapping(data.cast::<u8>().add(offset), pixel.as_mut_ptr(), 4);
            assert_eq!(AHardwareBuffer_unlock(buffer.buffer, core::ptr::null_mut()), 0);
            pixel
        };
        assert_eq!(center, RED, "slot {}", info.slot);
        (frame, info.slot)
    }

    // An exported ring of a session that makes its own device, and of one on
    // an OpenGL device, hands out hardware buffers with the host's usage
    // bits, which the CPU reads.
    #[test]
    fn an_exported_ring_hands_out_hardware_buffers() {
        let gl = device(MLN_RENDER_BACKEND_OPEN_GL);
        let mut capabilities = sized::<mln_gpu_device_capabilities>();
        // SAFETY: local arguments.
        unsafe { mln_gpu_device_get_capabilities(gl, &raw mut capabilities, NO_DIAGNOSTIC) };
        let mut devices = vec![0];
        if capabilities.export_kinds & MLN_GPU_EXPORT_KIND_FLAG_ANDROID_HARDWARE_BUFFER == 0 {
            eprintln!("skipped: the OpenGL device exports no hardware buffers");
        } else {
            devices.push(gl);
        }
        for device in devices {
            exported_ring_hands_out_hardware_buffers(device);
        }
        crate::base::tests::dispose(gl);
    }

    fn exported_ring_hands_out_hardware_buffers(device: mln_gpu_device) {
        let runtime = create();
        let map = red_map(runtime);
        let ring = mln_exported_ring_target {
            logical_size: mln_logical_size { width: 64, height: 48 },
            texture_count: 3,
            export_kinds: MLN_GPU_EXPORT_KIND_FLAG_ANDROID_HARDWARE_BUFFER,
            dma_buf_formats: core::ptr::null(),
            dma_buf_format_count: 0,
            android_hardware_buffer_usage: CPU_READ_OFTEN,
        };
        let target = mln_render_target {
            kind: MLN_RENDER_TARGET_KIND_EXPORTED_RING,
            data: mln_render_target_data { exported_ring: ring },
            ..sized()
        };
        let producer = MLN_GPU_SYNC_KIND_FLAG_SYNC_FD | MLN_GPU_SYNC_KIND_FLAG_CPU_COMPLETE;
        attach(map, &target, device, producer);
        let capabilities = capabilities(map);
        assert_eq!(capabilities.export_kind, MLN_GPU_EXPORT_KIND_ANDROID_HARDWARE_BUFFER, "device {device}");
        assert_eq!(capabilities.flags, MLN_RENDER_CAPABILITY_FRAME_ACQUISITION);
        // A sync file where the device has them.
        assert!(matches!(capabilities.producer_sync_kind, MLN_GPU_SYNC_SYNC_FD | MLN_GPU_SYNC_CPU_COMPLETE));
        // Two rounds of a frame in each buffer, which the host holds until
        // the round ends.
        for round in 0..2 {
            let mut frames = Vec::new();
            for token in 1..=3 {
                rendered(map, 10 * round + token);
                frames.push(read_frame(map, &capabilities));
            }
            let mut slots: Vec<u32> = frames.iter().map(|(_, slot)| *slot).collect();
            slots.sort_unstable();
            assert_eq!(slots, [0, 1, 2], "round {round}");
            for (frame, _) in frames {
                let done = mln_gpu_sync { kind: MLN_GPU_SYNC_CPU_COMPLETE, ..sized() };
                // SAFETY: a local sync.
                assert_eq!(unsafe { mln_acquired_frame_release(frame, &raw const done, NO_DIAGNOSTIC) }, MLN_STATUS_OK);
            }
        }
        release_map(map);
        release(runtime);
    }

    unsafe extern "C" fn send_update_generation(user_data: *mut c_void, result: *const mln_completion_result) {
        // SAFETY: the sender that `channel_completion` boxed, and the
        // library's result.
        unsafe {
            let sender = &*user_data.cast::<std::sync::mpsc::Sender<(mln_status, u64)>>();
            let _ = sender.send(((*result).status, (*result).render_update_generation));
        }
    }

    fn set_color_style(map: mln_map, color: &str) -> u64 {
        let (completion, receiver) = channel_completion::<(mln_status, u64)>(send_update_generation);
        let style = format!(
            r#"{{"version":8,"sources":{{}},"layers":[{{"id":"bg","type":"background","paint":{{"background-color":"{color}"}}}}]}}"#
        );
        // SAFETY: local arguments.
        let status = unsafe { mln_map_set_style(map, &style_text(&style), &raw const completion, NO_DIAGNOSTIC) };
        assert_eq!(status, MLN_STATUS_OK);
        let (status, generation) = receiver.recv().expect("the completion ran");
        assert_eq!(status, MLN_STATUS_OK);
        generation
    }

    /// Drains paced frame-result batches until a `RENDERED` frame satisfies
    /// `accept`, returning the newest matching result in the batch.
    fn wait_for_paced_frame(
        map: mln_map,
        mut accept: impl FnMut(&mln_render_frame_result) -> bool,
    ) -> mln_render_frame_result {
        loop {
            let seen = frame_wakes();
            let mut batch = crate::handles::NULL;
            let mut view = sized::<mln_render_frame_batch_view>();
            // SAFETY: local outputs.
            let status = unsafe { mln_map_drain_frame_results(map, &raw mut batch, &raw mut view, NO_DIAGNOSTIC) };
            assert_eq!(status, MLN_STATUS_OK);
            if batch == crate::handles::NULL {
                assert!(view.results.is_null());
            } else {
                assert_eq!(view.result_size as usize, size_of::<mln_render_frame_result>());
                // SAFETY: the batch's results, live until its disposal.
                let results = unsafe { core::slice::from_raw_parts(view.results, view.result_count) };
                for result in results {
                    assert_eq!(result.token, PACED_TOKEN, "only the pacing demands frames");
                }
                let matched = results
                    .iter()
                    .copied()
                    .rev()
                    .find(|result| result.disposition == MLN_RENDER_RESULT_RENDERED && accept(result));
                crate::base::tests::dispose(batch);
                if let Some(result) = matched {
                    return result;
                }
            }
            wait_for_frame_wake(seen);
        }
    }

    fn producer_sync_of(frame: crate::generated::types::mln_acquired_frame) -> mln_gpu_sync {
        let mut sync = sized::<mln_gpu_sync>();
        // SAFETY: a local output.
        assert_eq!(unsafe { mln_acquired_frame_get_producer_sync(frame, &raw mut sync, NO_DIAGNOSTIC) }, MLN_STATUS_OK);
        sync
    }

    /// Releases `frame` with `MLN_GPU_SYNC_SYNC_FD` when `fd` is `Some`, or
    /// `MLN_GPU_SYNC_CPU_COMPLETE` when `None`.
    fn release_frame(frame: crate::generated::types::mln_acquired_frame, fd: Option<i32>) {
        let sync = match fd {
            Some(fd) => mln_gpu_sync { kind: MLN_GPU_SYNC_SYNC_FD, handle: i64::from(fd).cast_unsigned(), ..sized() },
            None => mln_gpu_sync { kind: MLN_GPU_SYNC_CPU_COMPLETE, ..sized() },
        };
        // SAFETY: a live frame and a local sync whose fd (if any) the call takes.
        assert_eq!(unsafe { mln_acquired_frame_release(frame, &raw const sync, NO_DIAGNOSTIC) }, MLN_STATUS_OK);
    }

    /// Duplicates a producer `SYNC_FD` from `frame` when the frame exported
    /// one; returns `-1` only when Vulkan reported `CPU_COMPLETE` for an
    /// already-signaled semaphore.
    fn dup_producer_fd(frame: crate::generated::types::mln_acquired_frame) -> i32 {
        let sync = producer_sync_of(frame);
        match sync.kind {
            MLN_GPU_SYNC_SYNC_FD => {
                let fd = sync.handle as i32;
                assert!(fd >= 0, "expected a valid producer sync fd, got {fd}");
                // SAFETY: `fd` is a live sync file owned by `frame`.
                let dup = unsafe { libc::dup(fd) };
                assert!(dup >= 0, "dup of producer sync fd failed");
                dup
            }
            MLN_GPU_SYNC_CPU_COMPLETE => -1,
            other => panic!("unexpected producer sync kind {other}"),
        }
    }

    /// Acquires a frame from `map`, checks its `AHardwareBuffer` dimensions and
    /// `COMPOSER_OVERLAY` usage, and returns `(frame, slot)`.
    fn acquire_overlay_frame(
        map: mln_map,
        expected_size: (u32, u32),
    ) -> (crate::generated::types::mln_acquired_frame, u32) {
        let mut frame = 0;
        // SAFETY: a local output.
        assert_eq!(unsafe { mln_map_acquire_frame(map, &raw mut frame, NO_DIAGNOSTIC) }, MLN_STATUS_OK);
        assert_ne!(frame, 0);
        let buffer = texture_of(frame, MLN_ACQUIRED_FRAME_TEXTURE_KIND_ANDROID_HARDWARE_BUFFER).unwrap();
        // SAFETY: the variant that the kind names.
        let buffer = unsafe { buffer.android_hardware_buffer };
        let info = crate::acquired_frame::frame_info(frame);
        assert_eq!((info.width, info.height), expected_size);
        let mut desc = Desc::default();
        // SAFETY: the frame's live hardware buffer.
        unsafe { AHardwareBuffer_describe(buffer.buffer, &raw mut desc) };
        assert_eq!((desc.width, desc.height, desc.layers, desc.format), (expected_size.0, expected_size.1, 1, 1));
        assert_eq!(desc.usage & COMPOSER_OVERLAY, COMPOSER_OVERLAY);
        (frame, info.slot)
    }

    // An exported ring configured like a SurfaceControl host (4 slots,
    // COMPOSER_OVERLAY, AChoreographer pacing, and SYNC_FD producer/consumer
    // handoff) paces frames, rotates across slots on release, imports real
    // consumer sync fds when supported, and resizes while frames are held.
    #[test]
    fn an_exported_ring_round_trips_sync_fds_with_composer_overlay_and_choreographer() {
        let gl = device(MLN_RENDER_BACKEND_OPEN_GL);
        let mut capabilities = sized::<mln_gpu_device_capabilities>();
        // SAFETY: local arguments.
        unsafe { mln_gpu_device_get_capabilities(gl, &raw mut capabilities, NO_DIAGNOSTIC) };
        let mut devices = vec![0];
        if capabilities.export_kinds & MLN_GPU_EXPORT_KIND_FLAG_ANDROID_HARDWARE_BUFFER == 0 {
            eprintln!("skipped: the OpenGL device exports no hardware buffers");
        } else {
            devices.push(gl);
        }
        for device in devices {
            exported_ring_composer_overlay_sync_fd(device);
        }
        crate::base::tests::dispose(gl);
    }

    fn exported_ring_composer_overlay_sync_fd(device: mln_gpu_device) {
        let runtime = create();
        let map = red_map(runtime);
        let ring = mln_exported_ring_target {
            logical_size: mln_logical_size { width: 64, height: 48 },
            texture_count: 4,
            export_kinds: MLN_GPU_EXPORT_KIND_FLAG_ANDROID_HARDWARE_BUFFER,
            dma_buf_formats: core::ptr::null(),
            dma_buf_format_count: 0,
            android_hardware_buffer_usage: COMPOSER_OVERLAY,
        };
        let target = mln_render_target {
            kind: MLN_RENDER_TARGET_KIND_EXPORTED_RING,
            data: mln_render_target_data { exported_ring: ring },
            ..sized()
        };
        let producer = MLN_GPU_SYNC_KIND_FLAG_SYNC_FD | MLN_GPU_SYNC_KIND_FLAG_CPU_COMPLETE;
        attach(map, &target, device, producer);
        let capabilities = capabilities(map);
        assert_eq!(capabilities.export_kind, MLN_GPU_EXPORT_KIND_ANDROID_HARDWARE_BUFFER, "device {device}");
        assert_eq!(capabilities.texture_ring_depth, 4);

        let pacing = sized::<mln_frame_pacing_options>();
        // SAFETY: local pacing options on a live map with no redraw wake.
        assert_eq!(unsafe { mln_map_set_frame_pacing(map, &raw const pacing, NO_DIAGNOSTIC) }, MLN_STATUS_OK);

        // First paced frame from AChoreographer.
        let _first_result = wait_for_paced_frame(map, |_| true);
        let (first_frame, first_slot) = acquire_overlay_frame(map, (64, 48));

        let supports_consumer_sync_fd = capabilities.consumer_sync_kinds & MLN_GPU_SYNC_KIND_FLAG_SYNC_FD != 0;
        let first_release_fd = supports_consumer_sync_fd.then(|| dup_producer_fd(first_frame));
        release_frame(first_frame, first_release_fd);

        // Next paced frame rotates to a different slot rather than immediately
        // reusing `first_slot`.
        let green_gen = set_color_style(map, "green");
        let _second_result = wait_for_paced_frame(map, |result| result.map_update_generation >= green_gen);
        let (second_frame, second_slot) = acquire_overlay_frame(map, (64, 48));
        assert_ne!(second_slot, first_slot);
        let second_sync = producer_sync_of(second_frame);
        wait_for_producer(&second_sync);
        // Exercise `-1` as CPU_COMPLETE when SYNC_FD is supported.
        release_frame(second_frame, supports_consumer_sync_fd.then_some(-1));

        // Walk the remaining slots until `first_slot` is reused and verify its
        // GPU work completes cleanly after its consumer sync_fd wait.
        let mut held = Vec::new();
        let mut reused_first = false;
        let mut pre_resize_target_gen = 0;
        for color in ["blue", "yellow", "cyan"] {
            let style_gen = set_color_style(map, color);
            let result = wait_for_paced_frame(map, |result| result.map_update_generation >= style_gen);
            pre_resize_target_gen = result.generation;
            let (frame, slot) = acquire_overlay_frame(map, (64, 48));
            let sync = producer_sync_of(frame);
            wait_for_producer(&sync);
            if slot == first_slot {
                reused_first = true;
            }
            held.push(frame);
            if reused_first {
                break;
            }
        }
        assert!(reused_first, "expected ring to reuse slot {first_slot}");

        // Resize while holding frames: the next frame uses the new size and
        // releasing the retired old-size frames succeeds.
        let (resized, resized_rx) = channel_completion::<(mln_status, u64)>(send_update_generation);
        let extent = mln_logical_extent { width: 80, height: 40, scale_factor: 1.0 };
        // SAFETY: local arguments.
        assert_eq!(unsafe { mln_map_resize(map, extent, &raw const resized, NO_DIAGNOSTIC) }, MLN_STATUS_OK);
        let (resize_status, resize_update_gen) = resized_rx.recv().expect("the completion ran");
        assert_eq!(resize_status, MLN_STATUS_OK);
        let _after_resize = wait_for_paced_frame(map, |result| {
            result.generation > pre_resize_target_gen && result.map_update_generation >= resize_update_gen
        });
        let (resized_frame, _) = acquire_overlay_frame(map, (80, 40));
        release_frame(resized_frame, None);
        for frame in held {
            release_frame(frame, None);
        }

        // SAFETY: stop pacing with null options.
        assert_eq!(unsafe { mln_map_set_frame_pacing(map, core::ptr::null(), NO_DIAGNOSTIC) }, MLN_STATUS_OK);
        release_map(map);
        release(runtime);
    }
}
