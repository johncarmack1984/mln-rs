use super::*;
use crate::generated::types::MLN_STATUS_INVALID_ARGUMENT;

fn target(kind: u32, data: crate::generated::types::mln_render_target_data) -> mln_render_target {
    mln_render_target { size: size_of::<mln_render_target>() as u32, kind, data }
}

fn read(target: &mln_render_target, scale_factor: Option<f64>) -> Result<Target, mln_status> {
    // SAFETY: a local target.
    unsafe { read_target(target, scale_factor) }.map_err(|error| crate::error::error_status(&error))
}

fn wayland(display: *mut c_void, surface: *mut c_void) -> mln_render_target {
    use crate::generated::types::{mln_render_target_data, mln_wayland_surface_target};
    let logical_size = mln_logical_size { width: 64, height: 32 };
    let data = mln_wayland_surface_target { logical_size, display, surface };
    target(MLN_RENDER_TARGET_KIND_WAYLAND_SURFACE, mln_render_target_data { wayland_surface: data })
}

#[test]
fn targets_check_their_kind_size_and_objects() {
    use crate::generated::types::{
        mln_android_window_target, mln_metal_borrowed_textures_target, mln_metal_layer_target, mln_offscreen_target,
        mln_render_target_data,
    };
    let fake = NonNull::<c_void>::dangling().as_ptr();
    #[cfg(has_unix_window)]
    {
        let Ok(Target::Surface { size, kind, .. }) = read(&wayland(fake, fake), Some(2.0)) else {
            panic!("a Wayland surface is a surface target")
        };
        assert_eq!((size, kind), (Size::new(64, 32), SurfaceType::Wayland));
        assert_eq!(read(&wayland(core::ptr::null_mut(), fake), None).err(), Some(MLN_STATUS_INVALID_ARGUMENT));
        assert_eq!(read(&wayland(fake, core::ptr::null_mut()), None).err(), Some(MLN_STATUS_INVALID_ARGUMENT));
    }
    #[cfg(not(has_unix_window))]
    {
        assert!(matches!(read(&wayland(fake, fake), Some(2.0)), Ok(Target::Unsupported(_))));
        assert!(matches!(read(&wayland(core::ptr::null_mut(), fake), None), Ok(Target::Unsupported(_))));
    }

    let offscreen = |width, height| {
        let logical_size = mln_logical_size { width, height };
        let data = mln_render_target_data { offscreen: mln_offscreen_target { logical_size } };
        target(MLN_RENDER_TARGET_KIND_OFFSCREEN, data)
    };
    assert!(matches!(read(&offscreen(8, 8), Some(1.0)), Ok(Target::Offscreen(size)) if size == Size::new(8, 8)));
    assert_eq!(read(&offscreen(0, 8), None).err(), Some(MLN_STATUS_INVALID_ARGUMENT));
    // Only a scale factor makes the size too large.
    assert!(read(&offscreen(u32::MAX, 8), None).is_ok());
    assert_eq!(read(&offscreen(u32::MAX, 8), Some(2.0)).err(), Some(MLN_STATUS_INVALID_ARGUMENT));
    let mut unknown = offscreen(8, 8);
    unknown.kind = 99;
    assert_eq!(read(&unknown, None).err(), Some(MLN_STATUS_INVALID_ARGUMENT));
    let mut undersized = offscreen(8, 8);
    undersized.size -= 1;
    assert_eq!(read(&undersized, None).err(), Some(MLN_STATUS_INVALID_ARGUMENT));

    let logical_size = mln_logical_size { width: 8, height: 8 };
    let android = |window| {
        let data = mln_render_target_data { android_window: mln_android_window_target { logical_size, window } };
        target(MLN_RENDER_TARGET_KIND_ANDROID_WINDOW, data)
    };
    #[cfg(target_os = "android")]
    assert_eq!(read(&android(core::ptr::null_mut()), None).err(), Some(MLN_STATUS_INVALID_ARGUMENT));
    #[cfg(not(target_os = "android"))]
    {
        assert!(matches!(read(&android(fake), None), Ok(Target::Unsupported(_))));
        assert!(matches!(read(&android(core::ptr::null_mut()), None), Ok(Target::Unsupported(_))));
    }

    // Reading a layer target leaves the layer alone: the call retains it
    // once its handles check out.
    let metal = |layer| {
        let data = mln_render_target_data { metal_layer: mln_metal_layer_target { logical_size, layer } };
        target(MLN_RENDER_TARGET_KIND_METAL_LAYER, data)
    };
    #[cfg(backend_metal)]
    {
        assert!(matches!(read(&metal(fake), None), Ok(Target::Surface { kind: SurfaceType::MetalLayer, .. })));
        assert_eq!(read(&metal(core::ptr::null_mut()), None).err(), Some(MLN_STATUS_INVALID_ARGUMENT));
    }
    #[cfg(not(backend_metal))]
    {
        assert!(matches!(read(&metal(fake), None), Ok(Target::Unsupported(_))));
        assert!(matches!(read(&metal(core::ptr::null_mut()), None), Ok(Target::Unsupported(_))));
    }

    // Nor does reading a ring of Metal textures retain them.
    let textures = [fake];
    let ring = mln_metal_borrowed_textures_target {
        logical_size,
        physical_width: 8,
        physical_height: 8,
        textures: textures.as_ptr(),
        texture_count: textures.len(),
        depth_textures: core::ptr::null(),
        depth_texture_count: 0,
    };
    let data = mln_render_target_data { metal_borrowed_textures: ring };
    let ring = target(MLN_RENDER_TARGET_KIND_METAL_BORROWED_TEXTURES, data);
    #[cfg(backend_metal)]
    assert!(matches!(read(&ring, None), Ok(Target::Borrowed { .. })));
    #[cfg(not(backend_metal))]
    assert!(matches!(read(&ring, None), Ok(Target::Unsupported(_))));

    // OpenHarmony takes only its own windows: see the OpenHarmony test.
    #[cfg(target_env = "ohos")]
    assert_eq!(read(&ohos(8, 8, core::ptr::null_mut()), None).err(), Some(MLN_STATUS_INVALID_ARGUMENT));
    #[cfg(not(target_env = "ohos"))]
    {
        assert!(matches!(read(&ohos(8, 8, fake), None), Ok(Target::Unsupported(_))));
        assert!(matches!(read(&ohos(8, 8, core::ptr::null_mut()), None), Ok(Target::Unsupported(_))));
    }
}

/// An `OpenHarmony` target of `window`, `width` by `height` logical pixels.
fn ohos(width: u32, height: u32, window: *mut c_void) -> mln_render_target {
    use crate::generated::types::{mln_ohos_window_target, mln_render_target_data};
    let logical_size = mln_logical_size { width, height };
    let data = mln_render_target_data { ohos_window: mln_ohos_window_target { logical_size, window } };
    target(MLN_RENDER_TARGET_KIND_OHOS_WINDOW, data)
}

// An OpenHarmony window, of a consumer surface that nothing shows: the
// target takes a reference of its own, which outlives the host's, and
// presents on each backend that a device of the library's has, through
// the C API. The window has no buffer size of its own, so the session
// gives it the frames'. Once the consumer goes away, the session's
// frames find no window.
#[cfg(target_env = "ohos")]
#[test]
fn an_ohos_window_target_holds_its_window_and_presents_on_each_backend() {
    use std::os::fd::FromRawFd as _;

    use parking_lot::{Condvar, Mutex};

    use crate::generated::types::{
        MLN_FRAME_DEMAND_FORCE, MLN_GPU_DEVICE_OPTION_BACKEND, MLN_RENDER_CAPABILITY_PRESENTATION,
        MLN_RENDER_RESULT_RENDERED, MLN_RENDER_RESULT_TARGET_NOT_READY, MLN_RENDER_TARGET_KIND_FLAG_OHOS_WINDOW,
        MLN_STATUS_OK, mln_gpu_device_capabilities, mln_gpu_device_options, mln_render_capabilities,
    };
    use crate::gpu_device::{mln_gpu_device_create, mln_gpu_device_get_capabilities};
    use crate::map::mln_map_set_style;
    use crate::map::tests::{create_map, options, release_map, style_text};
    use crate::render_session::mln_map_get_render_capabilities;
    use crate::render_session::tests::{attach_options, demand, detach_target, sized, wait_for_result};
    use crate::runtime::tests::{Waiter, create, release};

    /// `OH_NativeBuffer_Config`.
    #[repr(C)]
    #[derive(Default)]
    struct BufferConfig {
        width: i32,
        height: i32,
        format: i32,
        usage: i32,
        stride: i32,
    }
    /// `OH_OnFrameAvailableListener`.
    #[repr(C)]
    struct FrameListener {
        context: *mut c_void,
        on_frame_available: unsafe extern "C" fn(context: *mut c_void),
    }
    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }
    #[link(name = "native_image")]
    unsafe extern "C" {
        fn OH_ConsumerSurface_Create() -> *mut c_void;
        fn OH_ConsumerSurface_SetDefaultUsage(image: *mut c_void, usage: u64) -> i32;
        fn OH_NativeImage_SetOnFrameAvailableListener(image: *mut c_void, listener: FrameListener) -> i32;
        fn OH_NativeImage_AcquireNativeWindow(image: *mut c_void) -> *mut c_void;
        fn OH_NativeImage_AcquireNativeWindowBuffer(
            image: *mut c_void,
            buffer: *mut *mut c_void,
            fence: *mut i32,
        ) -> i32;
        fn OH_NativeImage_ReleaseNativeWindowBuffer(image: *mut c_void, buffer: *mut c_void, fence: i32) -> i32;
        fn OH_NativeImage_Destroy(image: *mut *mut c_void);
    }
    #[link(name = "native_buffer")]
    unsafe extern "C" {
        fn OH_NativeBuffer_FromNativeWindowBuffer(buffer: *mut c_void, out: *mut *mut c_void) -> i32;
        fn OH_NativeBuffer_GetConfig(buffer: *mut c_void, config: *mut BufferConfig);
        fn OH_NativeBuffer_Map(buffer: *mut c_void, data: *mut *mut c_void) -> i32;
        fn OH_NativeBuffer_Unmap(buffer: *mut c_void) -> i32;
    }
    unsafe extern "C" {
        fn poll(fds: *mut PollFd, count: core::ffi::c_ulong, timeout: i32) -> i32;
    }
    const USAGE_CPU_READ: u64 = 1;
    const USAGE_HW_RENDER: u64 = 1 << 8;
    const POLLIN: i16 = 1;
    // `OH_NativeBuffer_Format`'s 8-bit RGB orders, with or without alpha.
    const RGBX_8888: i32 = 11;
    const RGBA_8888: i32 = 12;
    const BGRX_8888: i32 = 19;
    const BGRA_8888: i32 = 20;

    /// How many frames the consumer surfaces got, which their listener
    /// counts.
    static FRAMES: Mutex<u64> = Mutex::new(0);
    static FRAME_ARRIVED: Condvar = Condvar::new();
    unsafe extern "C" fn count_frame(_context: *mut c_void) {
        *FRAMES.lock() += 1;
        FRAME_ARRIVED.notify_all();
    }

    /// The size and the center pixel, as RGB, of the newest frame that
    /// `image` has, once it has one.
    ///
    /// # Safety
    ///
    /// `image` is a live consumer surface, whose listener counts its
    /// frames into `FRAMES`.
    unsafe fn newest_frame(image: *mut c_void) -> ((i32, i32), [u8; 3]) {
        let mut newest = None;
        loop {
            let seen = *FRAMES.lock();
            let (mut buffer, mut fence) = (core::ptr::null_mut(), -1);
            // SAFETY: the live image, and local outputs.
            if unsafe { OH_NativeImage_AcquireNativeWindowBuffer(image, &raw mut buffer, &raw mut fence) } != 0 {
                if newest.is_some() {
                    break;
                }
                let mut frames = FRAMES.lock();
                while *frames == seen {
                    FRAME_ARRIVED.wait(&mut frames);
                }
                continue;
            }
            if fence >= 0 {
                let mut wait = PollFd { fd: fence, events: POLLIN, revents: 0 };
                // SAFETY: one local pollfd, then the fence that is the
                // test's to close.
                unsafe {
                    poll(&raw mut wait, 1, -1);
                    drop(std::os::fd::OwnedFd::from_raw_fd(fence));
                }
            }
            let (mut native, mut data, mut config) =
                (core::ptr::null_mut(), core::ptr::null_mut(), BufferConfig::default());
            // SAFETY: the acquired buffer, until its release.
            unsafe {
                assert_eq!(OH_NativeBuffer_FromNativeWindowBuffer(buffer, &raw mut native), 0);
                OH_NativeBuffer_GetConfig(native, &raw mut config);
                assert_eq!(OH_NativeBuffer_Map(native, &raw mut data), 0, "the frame maps for the CPU");
            }
            let center = (config.height / 2) as usize * config.stride as usize + (config.width / 2) as usize * 4;
            // SAFETY: the mapped buffer holds `height` rows of `stride`
            // bytes.
            let [first, green, third, _] = unsafe { data.cast::<[u8; 4]>().byte_add(center).read() };
            let rgb = match config.format {
                RGBA_8888 | RGBX_8888 => [first, green, third],
                BGRA_8888 | BGRX_8888 => [third, green, first],
                format => panic!("the frame has 8-bit RGB pixels, not format {format}"),
            };
            // SAFETY: the mapped, acquired buffer, which the consumer
            // takes back.
            unsafe {
                OH_NativeBuffer_Unmap(native);
                OH_NativeImage_ReleaseNativeWindowBuffer(image, buffer, -1);
            }
            newest = Some(((config.width, config.height), rgb));
        }
        newest.expect("a frame")
    }

    let runtime = create();
    let map = create_map(runtime, &options(1.0));
    let styled = Waiter::new();
    let style =
        r#"{"version":8,"sources":{},"layers":[{"id":"bg","type":"background","paint":{"background-color":"red"}}]}"#;
    // SAFETY: local arguments.
    unsafe { mln_map_set_style(map, &style_text(style), &raw const styled.descriptor, core::ptr::null_mut()) };
    assert_eq!(styled.status(), MLN_STATUS_OK);

    // Memory that is no native object, which an attach turns down.
    let mut not_a_window = [0u64; 8];
    let not_a_window = not_a_window.as_mut_ptr().cast::<c_void>();
    let attached = Waiter::new();
    // SAFETY: local arguments.
    let status = unsafe {
        mln_map_attach_target(
            map,
            &ohos(8, 8, not_a_window),
            0,
            &attach_options(),
            &raw const attached.descriptor,
            core::ptr::null_mut(),
        )
    };
    assert_eq!(status, MLN_STATUS_INVALID_ARGUMENT);

    let mut presented = 0;
    for (index, (backend, value, _)) in gpu_device::BACKENDS.iter().enumerate() {
        let mut device_options = sized::<mln_gpu_device_options>();
        device_options.fields = MLN_GPU_DEVICE_OPTION_BACKEND;
        device_options.backend = *value;
        let mut device = 0;
        // SAFETY: local arguments.
        if unsafe { mln_gpu_device_create(&raw const device_options, &raw mut device, core::ptr::null_mut()) }
            != MLN_STATUS_OK
        {
            continue;
        }
        let mut capabilities = sized::<mln_gpu_device_capabilities>();
        // SAFETY: local arguments.
        unsafe { mln_gpu_device_get_capabilities(device, &raw mut capabilities, core::ptr::null_mut()) };
        if capabilities.target_kinds & MLN_RENDER_TARGET_KIND_FLAG_OHOS_WINDOW == 0 {
            crate::base::tests::dispose(device);
            continue;
        }
        // SAFETY: OpenHarmony's calls, whose image the test destroys.
        let mut image = unsafe { OH_ConsumerSurface_Create() };
        assert!(!image.is_null(), "a consumer surface");
        // SAFETY: as above, of the live image, which it destroys with
        // its listener.
        let window = unsafe {
            assert_eq!(OH_ConsumerSurface_SetDefaultUsage(image, USAGE_CPU_READ | USAGE_HW_RENDER), 0);
            let listener = FrameListener { context: core::ptr::null_mut(), on_frame_available: count_frame };
            assert_eq!(OH_NativeImage_SetOnFrameAvailableListener(image, listener), 0);
            OH_NativeImage_AcquireNativeWindow(image)
        };
        assert!(!window.is_null(), "the consumer surface's window");

        let (target, attach) = (ohos(48, 40, window), attach_options());
        let attached = Waiter::new();
        // SAFETY: local arguments.
        let status = unsafe {
            mln_map_attach_target(
                map,
                &raw const target,
                device,
                &raw const attach,
                &raw const attached.descriptor,
                core::ptr::null_mut(),
            )
        };
        crate::base::tests::dispose(device);
        assert_eq!((status, attached.status()), (MLN_STATUS_OK, MLN_STATUS_OK), "{backend:?}");
        let mut render_capabilities = sized::<mln_render_capabilities>();
        // SAFETY: local capabilities.
        unsafe { mln_map_get_render_capabilities(map, &raw mut render_capabilities, core::ptr::null_mut()) };
        assert_eq!(render_capabilities.flags, MLN_RENDER_CAPABILITY_PRESENTATION);
        let token = 10 * index as u64;
        assert_eq!(demand(map, MLN_FRAME_DEMAND_FORCE, token + 1), MLN_STATUS_OK);
        assert_eq!(wait_for_result(map).disposition, MLN_RENDER_RESULT_RENDERED, "{backend:?}");
        // SAFETY: the live image.
        assert_eq!(unsafe { newest_frame(image) }, ((48, 40), [0xff, 0, 0]), "{backend:?}");

        // A frame may still present to the window as its consumer goes,
        // and the next finds no window.
        // SAFETY: the image is the test's. The map holds the window.
        unsafe { OH_NativeImage_Destroy(&raw mut image) };
        assert_eq!(demand(map, MLN_FRAME_DEMAND_FORCE, token + 2), MLN_STATUS_OK);
        let first = wait_for_result(map).disposition;
        assert!([MLN_RENDER_RESULT_RENDERED, MLN_RENDER_RESULT_TARGET_NOT_READY].contains(&first), "{backend:?}");
        assert_eq!(demand(map, MLN_FRAME_DEMAND_FORCE, token + 3), MLN_STATUS_OK);
        assert_eq!(wait_for_result(map).disposition, MLN_RENDER_RESULT_TARGET_NOT_READY, "{backend:?}");
        detach_target(map);
        presented += 1;
    }
    assert!(presented > 0, "no backend presents to an OpenHarmony window");

    release_map(map);
    release(runtime);
}

/// An Xlib target of `window`, a winit window on X11, at `width` by
/// `height` logical pixels.
#[cfg(target_os = "linux")]
fn xlib(window: &winit::window::Window, width: u32, height: u32) -> mln_render_target {
    use crate::generated::types::{mln_render_target_data, mln_xlib_window_target};
    let (Ok(handle), Ok(display)) = (window.window_handle(), window.display_handle()) else {
        panic!("the window has handles")
    };
    let (RawWindowHandle::Xlib(handle), RawDisplayHandle::Xlib(display)) = (handle.as_raw(), display.as_raw()) else {
        panic!("the window is an Xlib window")
    };
    let display = display.display.map_or(core::ptr::null_mut(), NonNull::as_ptr);
    let logical_size = mln_logical_size { width, height };
    #[cfg_attr(
        target_pointer_width = "64",
        expect(clippy::useless_conversion, reason = "`c_ulong` is narrower on 32-bit targets")
    )]
    let window = u64::from(handle.window);
    let data = mln_xlib_window_target { logical_size, display, window };
    target(MLN_RENDER_TARGET_KIND_XLIB_WINDOW, mln_render_target_data { xlib_window: data })
}

// A window target, through the C API, on each backend: it presents,
// moves to another window, and takes a new scale factor. It needs an X server that the
// GPU can present to, as mln_runtime's surfaces_window test does.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "needs an X server"]
fn an_xlib_window_target_presents_moves_and_rescales_on_each_backend() {
    use winit::dpi::PhysicalSize;
    use winit::event_loop::EventLoop;
    use winit::platform::x11::EventLoopBuilderExtX11;
    use winit::window::Window;

    use crate::generated::types::{
        MLN_FRAME_DEMAND_FORCE, MLN_GPU_DEVICE_OPTION_BACKEND, MLN_RENDER_CAPABILITY_PRESENTATION,
        MLN_RENDER_RESULT_RENDERED, MLN_STATUS_OK, mln_gpu_device_options, mln_logical_extent, mln_render_capabilities,
    };
    use crate::gpu_device::mln_gpu_device_create;
    use crate::map::tests::{create_map, options, release_map, style_text};
    use crate::map::{mln_map_resize, mln_map_set_style};
    use crate::render_session::mln_map_get_render_capabilities;
    use crate::render_session::tests::{attach_options, demand, detach_target, sized, snapshot, wait_for_result};
    use crate::runtime::tests::{Waiter, create, release};

    let Ok(event_loop) = EventLoop::builder().with_x11().with_any_thread(true).build() else {
        panic!("an X11 event loop")
    };
    let window = |width, height| {
        #[expect(deprecated, reason = "the test runs no event loop to create windows from")]
        let window =
            event_loop.create_window(Window::default_attributes().with_inner_size(PhysicalSize::new(width, height)));
        window.unwrap_or_else(|error| panic!("an X11 window: {error}"))
    };
    let (first, second) = (window(64, 48), window(80, 40));
    let runtime = create();
    let map = create_map(runtime, &options(1.0));
    let styled = Waiter::new();
    let style =
        r#"{"version":8,"sources":{},"layers":[{"id":"bg","type":"background","paint":{"background-color":"red"}}]}"#;
    // SAFETY: local arguments.
    unsafe { mln_map_set_style(map, &style_text(style), &raw const styled.descriptor, core::ptr::null_mut()) };
    assert_eq!(styled.status(), MLN_STATUS_OK);
    let rendered = |map, token| {
        assert_eq!(demand(map, MLN_FRAME_DEMAND_FORCE, token), MLN_STATUS_OK);
        let result = wait_for_result(map);
        assert_eq!(result.disposition, MLN_RENDER_RESULT_RENDERED);
        result
    };

    // A target on a library device of each backend, then one that makes
    // its own.
    let mut devices: Vec<_> = gpu_device::BACKENDS
        .iter()
        .map(|(backend, value, _)| {
            let mut options = sized::<mln_gpu_device_options>();
            options.fields = MLN_GPU_DEVICE_OPTION_BACKEND;
            options.backend = *value;
            let mut device = 0;
            // SAFETY: local arguments.
            let status = unsafe { mln_gpu_device_create(&raw const options, &raw mut device, core::ptr::null_mut()) };
            assert_eq!(status, MLN_STATUS_OK, "a {backend:?} device");
            device
        })
        .collect();
    devices.push(0);
    for (index, device) in devices.into_iter().enumerate() {
        let token = 10 * index as u64;
        let (target, options) = (xlib(&first, 64, 48), attach_options());
        let attached = Waiter::new();
        // SAFETY: local arguments.
        let status = unsafe {
            mln_map_attach_target(
                map,
                &raw const target,
                device,
                &raw const options,
                &raw const attached.descriptor,
                core::ptr::null_mut(),
            )
        };
        crate::base::tests::dispose(device);
        assert_eq!((status, attached.status()), (MLN_STATUS_OK, MLN_STATUS_OK), "device {index}");
        let mut capabilities = sized::<mln_render_capabilities>();
        // SAFETY: local capabilities.
        unsafe { mln_map_get_render_capabilities(map, &raw mut capabilities, core::ptr::null_mut()) };
        assert_eq!(capabilities.flags, MLN_RENDER_CAPABILITY_PRESENTATION);
        rendered(map, token + 1);

        let (target, moved) = (xlib(&second, 80, 40), Waiter::new());
        // SAFETY: local arguments.
        let status =
            unsafe { mln_map_set_target(map, &raw const target, &raw const moved.descriptor, core::ptr::null_mut()) };
        assert_eq!((status, moved.status()), (MLN_STATUS_OK, MLN_STATUS_OK), "device {index}");
        assert_eq!(rendered(map, token + 2).view.extent.width, 80);

        let extent = mln_logical_extent { width: 40, height: 20, scale_factor: 2.0 };
        let resized = Waiter::new();
        // SAFETY: local arguments.
        let status = unsafe { mln_map_resize(map, extent, &raw const resized.descriptor, core::ptr::null_mut()) };
        assert_eq!((status, resized.status()), (MLN_STATUS_OK, MLN_STATUS_OK));
        assert_eq!(rendered(map, token + 3).view.extent.scale_factor, 2.0);
        assert_eq!(snapshot(map).map(|snapshot| snapshot.extent.scale_factor), Ok(2.0));
        detach_target(map);
    }

    release_map(map);
    release(runtime);
}
