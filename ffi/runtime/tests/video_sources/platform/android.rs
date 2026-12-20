//! Frames of Android hardware buffers, which OpenGL ES imports.

#![expect(unsafe_code, reason = "libnativewindow is the FFI here")]

use std::ffi::{c_int, c_void};
use std::ptr::NonNull;
use std::sync::OnceLock;

use mln_engine::video::{GpuFrame, VideoFrame, VideoPixels, YuvColor, YuvMatrix, YuvRange};
use mln_gfx::Size;

use super::super::{assert_quarters, quarter};
use super::{assert_yuv_quarters, backend, render_gpu};

/// `AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM`.
const FORMAT_R8G8B8A8_UNORM: u32 = 1;
/// `AHARDWAREBUFFER_FORMAT_Y8Cb8Cr8_420`.
const FORMAT_Y8CB8CR8_420: u32 = 0x23;
/// `AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN`.
const USAGE_CPU_WRITE_OFTEN: u64 = 3 << 4;
/// `AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE`.
const USAGE_GPU_SAMPLED_IMAGE: u64 = 1 << 8;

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

/// `AHardwareBuffer_Plane`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Plane {
    data: *mut u8,
    pixel_stride: u32,
    row_stride: u32,
}

/// `AHardwareBuffer_Planes`.
#[repr(C)]
struct Planes {
    count: u32,
    planes: [Plane; 4],
}

#[link(name = "nativewindow")]
unsafe extern "C" {
    fn AHardwareBuffer_allocate(desc: *const Desc, buffer: *mut *mut c_void) -> c_int;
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

type LockPlanes = unsafe extern "C" fn(*mut c_void, u64, c_int, *const c_void, *mut Planes) -> c_int;

/// `AHardwareBuffer_lockPlanes`, from API level 29, which the tests' level
/// doesn't link.
fn lock_planes() -> Option<LockPlanes> {
    static LOCK_PLANES: OnceLock<Option<LockPlanes>> = OnceLock::new();
    *LOCK_PLANES.get_or_init(|| {
        // SAFETY: libnativewindow is loaded, as the tests link it, and the
        // symbol has this signature.
        unsafe {
            let symbol = libc::dlsym(libc::RTLD_DEFAULT, c"AHardwareBuffer_lockPlanes".as_ptr());
            (!symbol.is_null()).then(|| std::mem::transmute::<*mut c_void, LockPlanes>(symbol))
        }
    })
}

/// A hardware buffer of `size` and `format` that the CPU writes and the GPU
/// samples, with the reference that a frame of it takes, or `None` where
/// Android allocates none.
fn allocate(size: Size, format: u32) -> Option<NonNull<c_void>> {
    let desc = Desc {
        width: size.width,
        height: size.height,
        layers: 1,
        format,
        usage: USAGE_CPU_WRITE_OFTEN | USAGE_GPU_SAMPLED_IMAGE,
        ..Desc::default()
    };
    let mut buffer = std::ptr::null_mut();
    // SAFETY: a valid description and output.
    let result = unsafe { AHardwareBuffer_allocate(&raw const desc, &raw mut buffer) };
    NonNull::new(buffer).filter(|_| result == 0)
}

fn frame_of(size: Size, buffer: NonNull<c_void>, color: YuvColor) -> VideoFrame {
    let pixels = VideoPixels::gpu(GpuFrame::AndroidHardwareBuffer {
        // SAFETY: transfers the reference acquired for this frame.
        buffer: unsafe { mln_gfx::video::NativeBuffer::from_raw(buffer) },
        color,
    });
    VideoFrame { size, pixels, time: None }
}

/// A frame of an RGBA hardware buffer whose quarters are the test's.
fn rgba_buffer_frame(size: Size) -> VideoFrame {
    let buffer = allocate(size, FORMAT_R8G8B8A8_UNORM).expect("an RGBA hardware buffer");
    let mut desc = Desc::default();
    let mut data = std::ptr::null_mut();
    // SAFETY: the buffer is alive and CPU-writable; its rows are `stride`
    // pixels apart while it is locked.
    unsafe {
        AHardwareBuffer_describe(buffer.as_ptr(), &raw mut desc);
        assert_eq!(
            0,
            AHardwareBuffer_lock(buffer.as_ptr(), USAGE_CPU_WRITE_OFTEN, -1, std::ptr::null(), &raw mut data)
        );
        let data = data.cast::<u8>();
        for y in 0..size.height {
            for x in 0..size.width {
                let [r, g, b] = quarter(size, x, y);
                let pixel = data.add(((y * desc.stride + x) * 4) as usize);
                std::ptr::copy_nonoverlapping([r, g, b, 255].as_ptr(), pixel, 4);
            }
        }
        assert_eq!(0, AHardwareBuffer_unlock(buffer.as_ptr(), std::ptr::null_mut()));
    }
    frame_of(size, buffer, YuvColor::default())
}

/// BT.601 limited-range YUV of an RGB color.
fn limited_bt601([r, g, b]: [u8; 3]) -> [u8; 3] {
    let (r, g, b) = (f64::from(r), f64::from(g), f64::from(b));
    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    let samples = [
        16.0 + 219.0 * y / 255.0,
        128.0 + 224.0 * (b - y) / (1.772 * 255.0),
        128.0 + 224.0 * (r - y) / (1.402 * 255.0),
    ];
    samples.map(|sample| sample.round().clamp(0.0, 255.0) as u8)
}

/// A frame of a 4:2:0 YUV hardware buffer whose quarters are the test's in
/// BT.601's limited range, or `None` where Android allocates or locks none.
fn yuv_buffer_frame(size: Size) -> Option<VideoFrame> {
    let lock_planes = lock_planes()?;
    let buffer = allocate(size, FORMAT_Y8CB8CR8_420)?;
    let mut planes =
        Planes { count: 0, planes: [Plane { data: std::ptr::null_mut(), pixel_stride: 0, row_stride: 0 }; 4] };
    // SAFETY: the buffer is alive and CPU-writable; its planes hold their
    // samples at their strides while it is locked.
    unsafe {
        let locked = lock_planes(buffer.as_ptr(), USAGE_CPU_WRITE_OFTEN, -1, std::ptr::null(), &raw mut planes);
        assert_eq!(0, locked, "locking the YUV buffer's planes");
        assert_eq!(3, planes.count);
        for (index, plane) in planes.planes[..3].iter().enumerate() {
            let (width, height, scale) = if index == 0 {
                (size.width, size.height, 1)
            } else {
                (size.width.div_ceil(2), size.height.div_ceil(2), 2)
            };
            for y in 0..height {
                for x in 0..width {
                    let sample = limited_bt601(quarter(size, x * scale, y * scale))[index];
                    *plane.data.add((y * plane.row_stride + x * plane.pixel_stride) as usize) = sample;
                }
            }
        }
        assert_eq!(0, AHardwareBuffer_unlock(buffer.as_ptr(), std::ptr::null_mut()));
    }
    Some(frame_of(size, buffer, YuvColor { matrix: YuvMatrix::Bt601, range: YuvRange::Limited }))
}

#[test]
fn an_rgba_hardware_buffer_draws_in_place() {
    let (image, refused) = render_gpu(rgba_buffer_frame(Size::new(64, 64)));
    assert!(!(refused && backend() == "gl"), "OpenGL ES refused the frame");
    assert_quarters(&image, "RGBA hardware buffer");
}

#[test]
fn a_yuv_hardware_buffer_draws_in_place() {
    let Some(frame) = yuv_buffer_frame(Size::new(64, 64)) else {
        eprintln!("Android allocates no CPU-writable YUV hardware buffer here");
        return;
    };
    let (image, refused) = render_gpu(frame);
    assert!(!(refused && backend() == "gl"), "OpenGL ES refused the frame");
    assert_yuv_quarters(&image, refused, "a YUV hardware buffer");
}
