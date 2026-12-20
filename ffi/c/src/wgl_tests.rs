// OpenGL on Windows through WGL: a library device renders offscreen and
// presents to a Win32 window, whose pixel format it sets, and a device that
// wraps the host's context renders into the host's textures and presents to
// the host's device context. The host reads each frame back with GL itself.

#[cfg(feature = "layer-background")]
use core::ffi::c_void;

#[cfg(feature = "layer-background")]
use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
#[cfg(feature = "layer-background")]
use windows_sys::Win32::Graphics::Gdi::{GetDC, HDC, ReleaseDC};
#[cfg(feature = "layer-background")]
use windows_sys::Win32::Graphics::OpenGL::{
    ChoosePixelFormat, GL_FRONT, GL_RGBA, GL_TEXTURE_2D, GL_UNSIGNED_BYTE, GetPixelFormat, HGLRC, PFD_DOUBLEBUFFER,
    PFD_DRAW_TO_WINDOW, PFD_MAIN_PLANE, PFD_SUPPORT_OPENGL, PFD_TYPE_RGBA, PIXELFORMATDESCRIPTOR, SetPixelFormat,
    glBindTexture, glDeleteTextures, glFinish, glGenTextures, glGetTexImage, glReadBuffer, glReadPixels, glTexImage2D,
    wglCreateContext, wglDeleteContext, wglGetProcAddress, wglMakeCurrent,
};
#[cfg(feature = "layer-background")]
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
#[cfg(feature = "layer-background")]
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, RegisterClassExW, SW_MINIMIZE, SW_SHOWNOACTIVATE, ShowWindow,
    WNDCLASSEXW, WS_POPUP,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{DispatchMessageW, MSG, PM_REMOVE, PeekMessageW, TranslateMessage};

use crate::acquired_frame::{frame_info, mln_acquired_frame_release, mln_map_acquire_frame, texture_of};
use crate::generated::types::{
    MLN_ACQUIRED_FRAME_TEXTURE_KIND_DXGI_SHARED_TEXTURE, MLN_ACQUIRED_FRAME_TEXTURE_KIND_OPEN_GL,
    MLN_FRAME_DEMAND_FORCE, MLN_GPU_DEVICE_OPTION_BACKEND, MLN_GPU_DEVICE_OPTION_OPEN_GL_CLIENT_API,
    MLN_GPU_EXPORT_KIND_DXGI_SHARED_HANDLE, MLN_GPU_EXPORT_KIND_FLAG_DXGI_SHARED_HANDLE, MLN_GPU_SYNC_CPU_COMPLETE,
    MLN_GPU_SYNC_KIND_FLAG_CPU_COMPLETE, MLN_OPEN_GL_CLIENT_API_GL, MLN_OPEN_GL_CLIENT_API_GLES,
    MLN_OPEN_GL_CONTEXT_PROVIDER_FLAG_WGL, MLN_RENDER_BACKEND_OPEN_GL, MLN_RENDER_CAPABILITY_FRAME_ACQUISITION,
    MLN_RENDER_RESULT_RENDERED, MLN_RENDER_TARGET_KIND_EXPORTED_RING, MLN_RENDER_TARGET_KIND_FLAG_EXPORTED_RING,
    MLN_RENDER_TARGET_KIND_FLAG_OFFSCREEN, MLN_RENDER_TARGET_KIND_FLAG_WIN32_WINDOW, MLN_STATUS_OK,
    MLN_STATUS_UNSUPPORTED, mln_diagnostic, mln_exported_ring_target, mln_gpu_device, mln_gpu_device_capabilities,
    mln_gpu_device_options, mln_gpu_sync, mln_logical_size, mln_map, mln_render_capabilities, mln_render_target,
    mln_render_target_data,
};
#[cfg(feature = "layer-background")]
use crate::generated::types::{
    MLN_GPU_DEVICE_KIND_WGL, MLN_RENDER_CAPABILITY_PRESENTATION, MLN_RENDER_RESULT_TARGET_NOT_READY,
    MLN_RENDER_TARGET_KIND_FLAG_OPEN_GL_BORROWED_TEXTURES, MLN_RENDER_TARGET_KIND_FLAG_OPEN_GL_SURFACE,
    MLN_RENDER_TARGET_KIND_OPEN_GL_BORROWED_TEXTURES, MLN_RENDER_TARGET_KIND_OPEN_GL_SURFACE,
    MLN_RENDER_TARGET_KIND_WIN32_WINDOW, mln_gpu_device_descriptor, mln_gpu_device_descriptor_data,
    mln_open_gl_borrowed_textures_target, mln_open_gl_surface_target, mln_wgl_context_descriptor,
    mln_win32_window_target,
};
#[cfg(feature = "layer-background")]
use crate::gpu_device::mln_gpu_device_wrap;
use crate::gpu_device::{mln_gpu_device_create, mln_gpu_device_get_capabilities};
use crate::map::mln_map_set_style;
use crate::map::tests::{create_map, options, release_map, style_text};
use crate::render_session::mln_map_get_render_capabilities;
#[cfg(feature = "layer-background")]
use crate::render_session::tests::detach_target;
use crate::render_session::tests::{attach_options, demand, offscreen_target, read_pixel, sized, wait_for_result};
use crate::render_target::mln_map_attach_target;
use crate::runtime::tests::{Waiter, create, release};

const NO_DIAGNOSTIC: *mut mln_diagnostic = core::ptr::null_mut();
#[cfg(feature = "layer-background")]
const RED: [u8; 4] = [255, 0, 0, 255];
const EXPECTED_BACKGROUND: [u8; 4] = if cfg!(feature = "layer-background") { [255, 0, 0, 255] } else { [0, 0, 0, 0] };
const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;

/// `"mln_c_test"`, as UTF-16.
#[cfg(feature = "layer-background")]
const CLASS: &[u16] = &[109, 108, 110, 95, 99, 95, 116, 101, 115, 116, 0];

#[cfg(feature = "layer-background")]
unsafe extern "system" fn window_procedure(window: HWND, message: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    // SAFETY: the system's arguments.
    unsafe { DefWindowProcW(window, message, w, l) }
}

/// A shown window of the host's, `WIDTH` by `HEIGHT` pixels.
#[cfg(feature = "layer-background")]
struct HostWindow(HWND);

#[cfg(feature = "layer-background")]
impl HostWindow {
    fn new() -> HostWindow {
        // SAFETY: the test's executable.
        let instance = unsafe { GetModuleHandleW(core::ptr::null()) };
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_procedure),
            hInstance: instance,
            lpszClassName: CLASS.as_ptr(),
            ..WNDCLASSEXW::default()
        };
        // SAFETY: a valid class, which may already be registered.
        unsafe { RegisterClassExW(&raw const class) };
        // SAFETY: the class is registered.
        let window = unsafe {
            CreateWindowExW(
                0,
                CLASS.as_ptr(),
                CLASS.as_ptr(),
                WS_POPUP,
                0,
                0,
                WIDTH as i32,
                HEIGHT as i32,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                instance,
                core::ptr::null(),
            )
        };
        assert!(!window.is_null(), "a window");
        // SAFETY: the live window.
        unsafe { ShowWindow(window, SW_SHOWNOACTIVATE) };
        pump();
        HostWindow(window)
    }
}

#[cfg(feature = "layer-background")]
impl Drop for HostWindow {
    fn drop(&mut self) {
        // SAFETY: the test's window, made on this thread.
        unsafe { DestroyWindow(self.0) };
        pump();
    }
}

/// Handles the thread's window messages.
fn pump() {
    // SAFETY: a local message.
    unsafe {
        let mut message: MSG = core::mem::zeroed();
        while PeekMessageW(&raw mut message, core::ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
            TranslateMessage(&raw const message);
            DispatchMessageW(&raw const message);
        }
    }
}

/// A context of the host's on `window`, whose pixel format it sets if the
/// window has none.
#[cfg(feature = "layer-background")]
struct HostContext {
    window: HWND,
    dc: HDC,
    context: HGLRC,
}

#[cfg(feature = "layer-background")]
impl HostContext {
    fn new(window: HWND) -> HostContext {
        // SAFETY: the live window.
        let dc = unsafe { GetDC(window) };
        // SAFETY: the window's device context.
        if unsafe { GetPixelFormat(dc) } == 0 {
            let descriptor = PIXELFORMATDESCRIPTOR {
                nSize: size_of::<PIXELFORMATDESCRIPTOR>() as u16,
                nVersion: 1,
                dwFlags: PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER,
                iPixelType: PFD_TYPE_RGBA,
                cColorBits: 32,
                cAlphaBits: 8,
                cDepthBits: 24,
                cStencilBits: 8,
                iLayerType: PFD_MAIN_PLANE as u8,
                ..PIXELFORMATDESCRIPTOR::default()
            };
            // SAFETY: as above, with a valid descriptor.
            unsafe {
                assert_ne!(SetPixelFormat(dc, ChoosePixelFormat(dc, &raw const descriptor), &raw const descriptor), 0);
            };
        }
        // SAFETY: as above, with a pixel format.
        let context = unsafe { wglCreateContext(dc) };
        assert!(!context.is_null(), "a WGL context");
        HostContext { window, dc, context }
    }

    /// Runs `f` with the context current.
    fn with<T>(&self, f: impl FnOnce() -> T) -> T {
        // SAFETY: the context, on the device context it was made for.
        assert_ne!(unsafe { wglMakeCurrent(self.dc, self.context) }, 0);
        let result = f();
        // SAFETY: the context is current.
        unsafe { wglMakeCurrent(core::ptr::null_mut(), core::ptr::null_mut()) };
        result
    }

    /// The pixel at the center of the window's front buffer.
    fn front_center(&self) -> [u8; 4] {
        self.with(|| {
            let mut pixel = [0u8; 4];
            // SAFETY: the context is current, and the pixel holds one.
            unsafe {
                glReadBuffer(GL_FRONT);
                glReadPixels(
                    WIDTH as i32 / 2,
                    HEIGHT as i32 / 2,
                    1,
                    1,
                    GL_RGBA,
                    GL_UNSIGNED_BYTE,
                    pixel.as_mut_ptr().cast(),
                );
            }
            pixel
        })
    }
}

#[cfg(feature = "layer-background")]
impl Drop for HostContext {
    fn drop(&mut self) {
        // SAFETY: the context is current nowhere, and the device context is
        // this one's, got on this thread.
        unsafe {
            wglDeleteContext(self.context);
            ReleaseDC(self.window, self.dc);
        }
    }
}

fn red_map(runtime: crate::generated::types::mln_runtime) -> mln_map {
    let map = create_map(runtime, &options(1.0));
    let styled = Waiter::new();
    let style =
        r#"{"version":8,"sources":{},"layers":[{"id":"bg","type":"background","paint":{"background-color":"red"}}]}"#;
    // SAFETY: local arguments.
    unsafe { mln_map_set_style(map, &style_text(style), &raw const styled.descriptor, NO_DIAGNOSTIC) };
    assert_eq!(styled.status(), MLN_STATUS_OK);
    map
}

fn attach(map: mln_map, target: &mln_render_target, device: mln_gpu_device) {
    let options = crate::generated::types::mln_render_attach_options {
        producer_sync_kinds: MLN_GPU_SYNC_KIND_FLAG_CPU_COMPLETE,
        ..attach_options()
    };
    let attached = Waiter::new();
    // SAFETY: local arguments.
    let status = unsafe {
        mln_map_attach_target(map, target, device, &raw const options, &raw const attached.descriptor, NO_DIAGNOSTIC)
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

fn device_capabilities(device: mln_gpu_device) -> mln_gpu_device_capabilities {
    let mut capabilities = sized::<mln_gpu_device_capabilities>();
    // SAFETY: local capabilities.
    let status = unsafe { mln_gpu_device_get_capabilities(device, &raw mut capabilities, NO_DIAGNOSTIC) };
    assert_eq!(status, MLN_STATUS_OK);
    capabilities
}

fn rendered(map: mln_map, token: u64) -> u32 {
    assert_eq!(demand(map, MLN_FRAME_DEMAND_FORCE, token), MLN_STATUS_OK);
    let disposition = wait_for_result(map).disposition;
    pump();
    disposition
}

/// Draws frames of the map, from `token` on, until the window's front
/// buffer shows red at its center: the system maps a new window after a
/// while, and a frame that presents before shows nowhere.
#[cfg(feature = "layer-background")]
fn wait_until_presented(map: mln_map, host: &HostContext, mut token: u64) {
    while host.front_center() != RED {
        assert_eq!(rendered(map, token), MLN_RENDER_RESULT_RENDERED);
        token += 1;
    }
}

/// A library device of OpenGL with `client_api`, or the status of its
/// creation.
fn gl_device(client_api: Option<u32>) -> Result<mln_gpu_device, crate::generated::types::mln_status> {
    let mut options = mln_gpu_device_options {
        fields: MLN_GPU_DEVICE_OPTION_BACKEND,
        backend: MLN_RENDER_BACKEND_OPEN_GL,
        ..sized()
    };
    if let Some(client_api) = client_api {
        options.fields |= MLN_GPU_DEVICE_OPTION_OPEN_GL_CLIENT_API;
        options.open_gl_client_api = client_api;
    }
    let mut device = 0;
    // SAFETY: local arguments.
    match unsafe { mln_gpu_device_create(&raw const options, &raw mut device, NO_DIAGNOSTIC) } {
        MLN_STATUS_OK => Ok(device),
        status => Err(status),
    }
}

#[cfg(feature = "layer-background")]
fn window_target(window: HWND) -> mln_render_target {
    let data = mln_win32_window_target {
        logical_size: mln_logical_size { width: WIDTH, height: HEIGHT },
        window: window.cast(),
    };
    mln_render_target {
        kind: MLN_RENDER_TARGET_KIND_WIN32_WINDOW,
        data: mln_render_target_data { win32_window: data },
        ..sized()
    }
}

// WGL is the provider here, and a library device renders desktop OpenGL by
// default, and no OpenGL ES.
#[test]
fn a_wgl_device_renders_desktop_open_gl_offscreen() {
    assert_eq!(
        crate::base::tests::library_capabilities().open_gl_context_providers,
        MLN_OPEN_GL_CONTEXT_PROVIDER_FLAG_WGL
    );
    assert_eq!(gl_device(Some(MLN_OPEN_GL_CLIENT_API_GLES)), Err(MLN_STATUS_UNSUPPORTED));
    let explicit = gl_device(Some(MLN_OPEN_GL_CLIENT_API_GL)).expect("a desktop OpenGL device");
    crate::base::tests::dispose(explicit);
    let device = gl_device(None).expect("a WGL device");
    let capabilities = device_capabilities(device);
    assert_eq!(capabilities.backend, MLN_RENDER_BACKEND_OPEN_GL);
    let kinds = MLN_RENDER_TARGET_KIND_FLAG_OFFSCREEN | MLN_RENDER_TARGET_KIND_FLAG_WIN32_WINDOW;
    assert_eq!(capabilities.target_kinds & kinds, kinds);

    let runtime = create();
    let map = red_map(runtime);
    attach(map, &offscreen_target(WIDTH, HEIGHT), device);
    assert_eq!(rendered(map, 1), MLN_RENDER_RESULT_RENDERED);
    assert_eq!(read_pixel(map), (MLN_STATUS_OK, Some((WIDTH, HEIGHT, EXPECTED_BACKGROUND))));
    release_map(map);
    crate::base::tests::dispose(device);
    release(runtime);
}

// A Win32 window target on a WGL device sets the window's pixel format and
// presents to it, which the host reads back, and finishes its frames
// unrendered while the window is minimized.
#[cfg(feature = "layer-background")]
#[test]
fn a_win32_window_target_presents_on_a_wgl_device() {
    let device = gl_device(None).expect("a WGL device");
    let runtime = create();
    let map = red_map(runtime);
    let window = HostWindow::new();
    attach(map, &window_target(window.0), device);
    assert_eq!(capabilities(map).flags, MLN_RENDER_CAPABILITY_PRESENTATION);
    assert_eq!(rendered(map, 1), MLN_RENDER_RESULT_RENDERED);
    // The host's context reads the window's front buffer, in the pixel
    // format that the map set.
    let host = HostContext::new(window.0);
    // SAFETY: the window's device context.
    assert_ne!(unsafe { GetPixelFormat(host.dc) }, 0);
    wait_until_presented(map, &host, 10);

    // SAFETY: the live window.
    unsafe { ShowWindow(window.0, SW_MINIMIZE) };
    pump();
    assert_eq!(rendered(map, 2), MLN_RENDER_RESULT_TARGET_NOT_READY);
    // SAFETY: as above.
    unsafe { ShowWindow(window.0, SW_SHOWNOACTIVATE) };
    pump();
    assert_eq!(rendered(map, 3), MLN_RENDER_RESULT_RENDERED);
    release_map(map);
    drop(host);
    drop(window);
    crate::base::tests::dispose(device);
    release(runtime);
}

// A device that wraps the host's WGL context renders into the host's
// textures, which the host reads, and presents to the host's device
// context.
#[cfg(feature = "layer-background")]
#[test]
fn a_wrapped_wgl_context_renders_into_host_textures_and_surfaces() {
    let window = HostWindow::new();
    let host = HostContext::new(window.0);
    let descriptor = mln_gpu_device_descriptor {
        size: size_of::<mln_gpu_device_descriptor>() as u32,
        kind: MLN_GPU_DEVICE_KIND_WGL,
        data: mln_gpu_device_descriptor_data {
            wgl: mln_wgl_context_descriptor {
                device_context: host.dc,
                share_context: host.context,
                get_proc_address: wglGetProcAddress as *mut c_void,
            },
        },
    };
    let mut device = 0;
    // SAFETY: local arguments, and the host's live context.
    let status = unsafe { mln_gpu_device_wrap(&raw const descriptor, &raw mut device, NO_DIAGNOSTIC) };
    assert_eq!(status, MLN_STATUS_OK);
    let kinds = MLN_RENDER_TARGET_KIND_FLAG_OPEN_GL_SURFACE | MLN_RENDER_TARGET_KIND_FLAG_OPEN_GL_BORROWED_TEXTURES;
    assert_eq!(device_capabilities(device).target_kinds & kinds, kinds);
    let runtime = create();
    let map = red_map(runtime);

    // Two textures of the host's, which the session renders into.
    let mut textures = [0u32; 2];
    host.with(|| {
        // SAFETY: the context is current.
        unsafe {
            glGenTextures(2, textures.as_mut_ptr());
            for &texture in &textures {
                glBindTexture(GL_TEXTURE_2D, texture);
                // GL_RGBA8.
                glTexImage2D(
                    GL_TEXTURE_2D,
                    0,
                    0x8058,
                    WIDTH as i32,
                    HEIGHT as i32,
                    0,
                    GL_RGBA,
                    GL_UNSIGNED_BYTE,
                    core::ptr::null(),
                );
            }
            glBindTexture(GL_TEXTURE_2D, 0);
            glFinish();
        }
    });
    let ring = mln_open_gl_borrowed_textures_target {
        logical_size: mln_logical_size { width: WIDTH, height: HEIGHT },
        physical_width: WIDTH,
        physical_height: HEIGHT,
        textures: textures.as_ptr(),
        texture_count: textures.len(),
        target: GL_TEXTURE_2D,
        depth_textures: core::ptr::null(),
        depth_texture_count: 0,
    };
    let target = mln_render_target {
        kind: MLN_RENDER_TARGET_KIND_OPEN_GL_BORROWED_TEXTURES,
        data: mln_render_target_data { open_gl_borrowed_textures: ring },
        ..sized()
    };
    attach(map, &target, device);
    assert_eq!(capabilities(map).flags, MLN_RENDER_CAPABILITY_FRAME_ACQUISITION);
    for token in 1..=2 {
        assert_eq!(rendered(map, token), MLN_RENDER_RESULT_RENDERED);
        let mut frame = 0;
        // SAFETY: a local output.
        assert_eq!(unsafe { mln_map_acquire_frame(map, &raw mut frame, NO_DIAGNOSTIC) }, MLN_STATUS_OK);
        // SAFETY: the variant that the kind names.
        let texture = unsafe { texture_of(frame, MLN_ACQUIRED_FRAME_TEXTURE_KIND_OPEN_GL).unwrap().open_gl };
        let info = frame_info(frame);
        assert_eq!((info.width, info.height, texture.target), (WIDTH, HEIGHT, GL_TEXTURE_2D));
        let pixels = host.with(|| {
            let mut pixels = vec![0u8; (WIDTH * HEIGHT * 4) as usize];
            // SAFETY: the context is current, and the buffer holds the
            // texture.
            unsafe {
                glBindTexture(GL_TEXTURE_2D, texture.texture);
                glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels.as_mut_ptr().cast());
                glBindTexture(GL_TEXTURE_2D, 0);
            }
            pixels
        });
        let center = ((HEIGHT / 2 * WIDTH + WIDTH / 2) * 4) as usize;
        assert_eq!(pixels[center..center + 4], RED, "frame {token}");
        let done = mln_gpu_sync { kind: MLN_GPU_SYNC_CPU_COMPLETE, ..sized() };
        // SAFETY: a local sync.
        assert_eq!(unsafe { mln_acquired_frame_release(frame, &raw const done, NO_DIAGNOSTIC) }, MLN_STATUS_OK);
    }
    detach_target(map);

    // The host's device context, which the map presents to.
    let surface = mln_open_gl_surface_target {
        logical_size: mln_logical_size { width: WIDTH, height: HEIGHT },
        surface: host.dc,
    };
    let target = mln_render_target {
        kind: MLN_RENDER_TARGET_KIND_OPEN_GL_SURFACE,
        data: mln_render_target_data { open_gl_surface: surface },
        ..sized()
    };
    attach(map, &target, device);
    assert_eq!(capabilities(map).flags, MLN_RENDER_CAPABILITY_PRESENTATION);
    assert_eq!(rendered(map, 3), MLN_RENDER_RESULT_RENDERED);
    wait_until_presented(map, &host, 4);
    release_map(map);

    host.with(|| {
        // SAFETY: the context is current, and the textures are its.
        unsafe { glDeleteTextures(2, textures.as_ptr()) };
    });
    crate::base::tests::dispose(device);
    release(runtime);
    drop(host);
    drop(window);
}

// A WGL device with WGL_NV_DX_interop2 exports DXGI shared textures through an
// exported ring, and reports no DXGI export kind where the driver lacks it.
#[test]
fn a_wgl_exported_ring_shares_dxgi_textures() {
    let device = gl_device(None).expect("a WGL device");
    let caps = device_capabilities(device);
    if caps.export_kinds & MLN_GPU_EXPORT_KIND_FLAG_DXGI_SHARED_HANDLE == 0 {
        assert_eq!(caps.target_kinds & MLN_RENDER_TARGET_KIND_FLAG_EXPORTED_RING, 0);
        crate::base::tests::dispose(device);
        return;
    }
    assert_ne!(caps.target_kinds & MLN_RENDER_TARGET_KIND_FLAG_EXPORTED_RING, 0);
    let ring = mln_exported_ring_target {
        logical_size: mln_logical_size { width: WIDTH, height: HEIGHT },
        texture_count: 3,
        export_kinds: MLN_GPU_EXPORT_KIND_FLAG_DXGI_SHARED_HANDLE,
        dma_buf_formats: core::ptr::null(),
        dma_buf_format_count: 0,
        android_hardware_buffer_usage: 0,
    };
    let target = mln_render_target {
        kind: MLN_RENDER_TARGET_KIND_EXPORTED_RING,
        data: mln_render_target_data { exported_ring: ring },
        ..sized()
    };
    let runtime = create();
    let map = red_map(runtime);
    // WGL exported rings unlock their interop textures for DXGI readers and
    // expose no OpenGL texture, so keeping depth is unsupported.
    let depth_options = crate::generated::types::mln_render_attach_options {
        producer_sync_kinds: MLN_GPU_SYNC_KIND_FLAG_CPU_COMPLETE,
        keep_depth: true,
        ..attach_options()
    };
    let depth_attached = Waiter::new();
    // SAFETY: local arguments.
    let depth_status = unsafe {
        mln_map_attach_target(
            map,
            &raw const target,
            device,
            &raw const depth_options,
            &raw const depth_attached.descriptor,
            NO_DIAGNOSTIC,
        )
    };
    assert_eq!(depth_status, MLN_STATUS_UNSUPPORTED);
    attach(map, &target, device);
    let render_caps = capabilities(map);
    assert_eq!(render_caps.export_kind, MLN_GPU_EXPORT_KIND_DXGI_SHARED_HANDLE);
    assert_eq!(render_caps.flags, MLN_RENDER_CAPABILITY_FRAME_ACQUISITION);
    for token in 1..=4 {
        assert_eq!(rendered(map, token), MLN_RENDER_RESULT_RENDERED);
        let mut frame = 0;
        // SAFETY: local output.
        assert_eq!(unsafe { mln_map_acquire_frame(map, &raw mut frame, NO_DIAGNOSTIC) }, MLN_STATUS_OK);
        assert_eq!(texture_of(frame, MLN_ACQUIRED_FRAME_TEXTURE_KIND_OPEN_GL).err(), Some(MLN_STATUS_UNSUPPORTED));
        let shared = texture_of(frame, MLN_ACQUIRED_FRAME_TEXTURE_KIND_DXGI_SHARED_TEXTURE).unwrap();
        // SAFETY: the variant that the kind names.
        let shared = unsafe { shared.dxgi_shared_texture };
        let info = frame_info(frame);
        assert_eq!((info.width, info.height), (WIDTH, HEIGHT));
        assert!(!shared.handle.is_null());
        let done = mln_gpu_sync { kind: MLN_GPU_SYNC_CPU_COMPLETE, ..sized() };
        // SAFETY: local sync.
        assert_eq!(unsafe { mln_acquired_frame_release(frame, &raw const done, NO_DIAGNOSTIC) }, MLN_STATUS_OK);
    }
    release_map(map);
    crate::base::tests::dispose(device);
    release(runtime);
}

// A separate D3D11 device reading the exported DXGI shared textures must see
// each frame's blitted pixels immediately under `MLN_GPU_SYNC_CPU_COMPLETE`,
// both on a slot's first frame and when a slot is reused after release.
#[cfg(feature = "layer-background")]
#[test]
fn a_wgl_exported_ring_flushes_frames_for_cross_device_dxgi_reads() {
    use mln_style::hash::HashMap;
    use windows::Win32::Foundation::{HANDLE, HMODULE};
    use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_UNKNOWN, D3D_FEATURE_LEVEL};
    use windows::Win32::Graphics::Direct3D11::{
        D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_FLAG, D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE, D3D11_SDK_VERSION,
        D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING, D3D11CreateDevice, ID3D11Device, ID3D11Device1, ID3D11DeviceContext,
        ID3D11Texture2D,
    };
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC};
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
    use windows::core::Interface as _;

    struct D3d11Reader {
        device: ID3D11Device1,
        context: ID3D11DeviceContext,
        staging: ID3D11Texture2D,
        opened: HashMap<usize, ID3D11Texture2D>,
    }

    impl D3d11Reader {
        fn open_for_handle(handle: *mut c_void) -> Option<Self> {
            // SAFETY: plain DXGI factory enumeration and D3D11 device creation.
            let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.ok()?;
            for index in 0.. {
                // SAFETY: `factory` is live.
                let Ok(adapter) = (unsafe { factory.EnumAdapters1(index) }) else { break };
                let (mut dev, mut ctx): (Option<ID3D11Device>, Option<ID3D11DeviceContext>) = (None, None);
                // SAFETY: `adapter` is live, with local output pointers.
                if unsafe {
                    D3D11CreateDevice(
                        &adapter,
                        D3D_DRIVER_TYPE_UNKNOWN,
                        HMODULE::default(),
                        D3D11_CREATE_DEVICE_FLAG(0),
                        None,
                        D3D11_SDK_VERSION,
                        Some(&raw mut dev),
                        None::<*mut D3D_FEATURE_LEVEL>,
                        Some(&raw mut ctx),
                    )
                }
                .is_err()
                {
                    continue;
                }
                let (Some(dev), Some(context)) = (dev, ctx) else { continue };
                let Ok(device) = dev.cast::<ID3D11Device1>() else { continue };
                // SAFETY: `handle` is an exported DXGI shared NT handle from a live acquired frame.
                let Ok(first) = (unsafe { device.OpenSharedResource1::<ID3D11Texture2D>(HANDLE(handle)) }) else {
                    continue;
                };
                let desc = D3D11_TEXTURE2D_DESC {
                    Width: WIDTH,
                    Height: HEIGHT,
                    MipLevels: 1,
                    ArraySize: 1,
                    Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Usage: D3D11_USAGE_STAGING,
                    BindFlags: 0,
                    CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                    MiscFlags: 0,
                };
                let mut staging = None;
                // SAFETY: `device` is live and `desc` is valid.
                unsafe { device.CreateTexture2D(&raw const desc, None, Some(&raw mut staging)) }
                    .expect("a staging texture");
                let mut opened = HashMap::default();
                opened.insert(handle as usize, first);
                return Some(Self { device, context, staging: staging.expect("staging"), opened });
            }
            None
        }

        fn read_center_bgra(&mut self, handle: *mut c_void) -> [u8; 4] {
            let texture = self.opened.entry(handle as usize).or_insert_with(|| {
                // SAFETY: `handle` is a live DXGI shared NT handle on this adapter.
                unsafe { self.device.OpenSharedResource1::<ID3D11Texture2D>(HANDLE(handle)) }
                    .expect("OpenSharedResource1")
            });
            // SAFETY: `staging` and `texture` belong to `self.device` with matching size and format.
            unsafe {
                self.context.CopyResource(&self.staging, &*texture);
                let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
                self.context
                    .Map(&self.staging, 0, D3D11_MAP_READ, 0, Some(&raw mut mapped))
                    .expect("Map staging texture");
                let row = mapped.pData.cast::<u8>().add((HEIGHT / 2) as usize * mapped.RowPitch as usize);
                let pixel = row.add((WIDTH / 2) as usize * 4);
                let bgra = [pixel.read(), pixel.add(1).read(), pixel.add(2).read(), pixel.add(3).read()];
                self.context.Unmap(&self.staging, 0);
                bgra
            }
        }
    }

    let device = gl_device(None).expect("a WGL device");
    let caps = device_capabilities(device);
    if caps.export_kinds & MLN_GPU_EXPORT_KIND_FLAG_DXGI_SHARED_HANDLE == 0 {
        crate::base::tests::dispose(device);
        return;
    }
    let ring = mln_exported_ring_target {
        logical_size: mln_logical_size { width: WIDTH, height: HEIGHT },
        texture_count: 3,
        export_kinds: MLN_GPU_EXPORT_KIND_FLAG_DXGI_SHARED_HANDLE,
        dma_buf_formats: core::ptr::null(),
        dma_buf_format_count: 0,
        android_hardware_buffer_usage: 0,
    };
    let target = mln_render_target {
        kind: MLN_RENDER_TARGET_KIND_EXPORTED_RING,
        data: mln_render_target_data { exported_ring: ring },
        ..sized()
    };
    let runtime = create();
    let map = create_map(runtime, &options(1.0));
    attach(map, &target, device);
    let mut reader: Option<D3d11Reader> = None;

    let colors = [("#ff0000", [0u8, 0, 255, 255]), ("#00ff00", [0u8, 255, 0, 255]), ("#0000ff", [255u8, 0, 0, 255])];
    for (index, (css, expected_bgra)) in colors.iter().enumerate() {
        let style = format!(
            r#"{{"version":8,"transition":{{"duration":0,"delay":0}},"sources":{{}},"layers":[{{"id":"bg","type":"background","paint":{{"background-color":"{css}"}}}}]}}"#
        );
        let styled = Waiter::new();
        // SAFETY: local arguments.
        unsafe { mln_map_set_style(map, &style_text(&style), &raw const styled.descriptor, NO_DIAGNOSTIC) };
        assert_eq!(styled.status(), MLN_STATUS_OK);

        assert_eq!(rendered(map, (index + 1) as u64), MLN_RENDER_RESULT_RENDERED);
        let mut frame = 0;
        // SAFETY: local output.
        assert_eq!(unsafe { mln_map_acquire_frame(map, &raw mut frame, NO_DIAGNOSTIC) }, MLN_STATUS_OK);
        let shared = texture_of(frame, MLN_ACQUIRED_FRAME_TEXTURE_KIND_DXGI_SHARED_TEXTURE).unwrap();
        // SAFETY: the variant that the kind names.
        let shared = unsafe { shared.dxgi_shared_texture };
        let reader = reader.get_or_insert_with(|| {
            D3d11Reader::open_for_handle(shared.handle).expect("a separate D3D11 device on the WGL adapter")
        });
        let bgra = reader.read_center_bgra(shared.handle);
        let done = mln_gpu_sync { kind: MLN_GPU_SYNC_CPU_COMPLETE, ..sized() };
        // SAFETY: local sync.
        assert_eq!(unsafe { mln_acquired_frame_release(frame, &raw const done, NO_DIAGNOSTIC) }, MLN_STATUS_OK);
        assert_eq!(bgra, *expected_bgra, "frame {} ({css}) should be visible immediately after acquire", index + 1);
    }

    release_map(map);
    crate::base::tests::dispose(device);
    release(runtime);
}
