//! Video frames: color spaces, plane layouts, and imported GPU planes for
//! [`Gpu::import_sampled_planes`](crate::gpu::Gpu::import_sampled_planes).

#[cfg(target_os = "android")]
mod android;
#[cfg(target_env = "ohos")]
mod ohos;

#[cfg(unix)]
use crate::Size;
#[cfg(unix)]
use crate::gpu::{GpuError, TextureFormat};
use crate::gpu::{GpuImageSource, TextureId};

/// The matrix that turns a YUV frame's samples into RGB.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum YuvMatrix {
    /// ITU-R BT.601, of standard-definition video.
    Bt601,
    /// ITU-R BT.709, of high-definition video.
    #[default]
    Bt709,
    /// ITU-R BT.2020, of ultra-high-definition video.
    Bt2020,
}

/// The range of a YUV frame's 8-bit samples.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum YuvRange {
    /// Luma from 16 to 235, chroma from 16 to 240: most video.
    #[default]
    Limited,
    /// Every sample from 0 to 255, as JPEG has them.
    Full,
}

/// How a YUV frame's samples are RGB colors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct YuvColor {
    pub matrix: YuvMatrix,
    pub range: YuvRange,
}

impl YuvColor {
    /// The standard color space for a frame of `height` pixels when the
    /// container omits color metadata (SD BT.601, HD BT.709, UHD BT.2020;
    /// limited range).
    #[must_use]
    pub const fn default_for_height(height: u32) -> YuvColor {
        let matrix = if height >= 2160 {
            YuvMatrix::Bt2020
        } else if height > 576 {
            YuvMatrix::Bt709
        } else {
            YuvMatrix::Bt601
        };
        YuvColor { matrix, range: YuvRange::Limited }
    }

    /// The rows of the matrix that turns `(y, u, v, 1)`, each sample from 0
    /// to 1, into straight RGB: each row is the weights of the three samples
    /// and the offset.
    #[must_use]
    pub fn to_rgb_rows(self) -> [[f32; 4]; 3] {
        let (kr, kb) = match self.matrix {
            YuvMatrix::Bt601 => (0.299, 0.114),
            YuvMatrix::Bt709 => (0.2126, 0.0722),
            YuvMatrix::Bt2020 => (0.2627, 0.0593),
        };
        let kg = 1.0 - kr - kb;
        // The samples' scales and offsets, from the range into 0..1 for luma
        // and -0.5..0.5 for chroma.
        let (y_scale, y_offset, c_scale) = match self.range {
            YuvRange::Limited => (255.0 / 219.0, -16.0 / 255.0, 255.0 / 224.0),
            YuvRange::Full => (1.0, 0.0, 1.0),
        };
        let c_offset = -128.0 / 255.0;
        // R = Y' + 2(1 - kr) Cr; B = Y' + 2(1 - kb) Cb; G from the two.
        let r_v = 2.0 * (1.0 - kr);
        let b_u = 2.0 * (1.0 - kb);
        let g_u = -b_u * kb / kg;
        let g_v = -r_v * kr / kg;
        let row = |u: f64, v: f64| {
            let (y, u, v) = (y_scale, u * c_scale, v * c_scale);
            let offset = y * y_offset + (u + v) * c_offset;
            [y as f32, u as f32, v as f32, offset as f32]
        };
        [row(0.0, r_v), row(g_u, g_v), row(b_u, 0.0)]
    }
}

/// One plane of a frame in memory: rows from the top, `stride` bytes apart.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuPlane {
    pub data: Vec<u8>,
    /// The bytes from the start of one row to the start of the next, at
    /// least the plane's width in bytes.
    pub stride: usize,
}

/// How a frame's planes hold its pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PlaneLayout {
    /// One plane of premultiplied RGBA (or premultiplied BGRA, which the
    /// texture's format swizzles).
    Rgba,
    /// A luma plane and a plane of interleaved Cb and Cr at half size.
    Nv12,
    /// Luma, Cb and Cr planes, the chroma at half size.
    I420,
}

impl PlaneLayout {
    /// The number of plane textures this layout requires.
    #[must_use]
    pub const fn plane_count(self) -> usize {
        match self {
            PlaneLayout::Rgba => 1,
            PlaneLayout::Nv12 => 2,
            PlaneLayout::I420 => 3,
        }
    }
}

/// A frame's planes as textures of a backend, from
/// [`Gpu::import_sampled_planes`](crate::gpu::Gpu::import_sampled_planes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportedPlanes {
    pub layout: PlaneLayout,
    /// One sampled texture per plane of `layout`, which the caller
    /// destroys.
    pub planes: Vec<TextureId>,
    pub color: YuvColor,
    /// Whether the plane textures are GL `TEXTURE_EXTERNAL_OES` textures,
    /// which only `samplerExternalOES` samples.
    pub external: bool,
}

/// A frame in GPU memory, by the platform's handle on it, wrapped in a
/// [`GpuImage`](crate::gpu::GpuImage) for
/// [`Gpu::import_sampled_planes`](crate::gpu::Gpu::import_sampled_planes).
///
/// Producers that need to hold a decoder buffer or ring lease until the GPU
/// finishes reading attach it with
/// [`GpuImage::with_owner`](crate::gpu::GpuImage::with_owner).
#[derive(Debug)]
#[non_exhaustive]
pub enum GpuFrame {
    /// A `CVPixelBufferRef` backed by an IOSurface, which the frame
    /// retains: premultiplied BGRA, or biplanar 4:2:0 YUV.
    #[cfg(target_vendor = "apple")]
    CvPixelBuffer { buffer: NativeBuffer, color: YuvColor },
    /// A D3D11 or D3D12 texture's shared NT handle, which the frame closes
    /// when it drops: BGRA or RGBA ([`PlaneLayout::Rgba`]), or NV12. The
    /// producer's writes to the texture have finished when it hands the frame
    /// over, and it doesn't write the texture again: the importer waits for no
    /// keyed mutex or fence. D3D12 producers must hand off the texture in
    /// `D3D12_RESOURCE_STATE_COMMON`.
    #[cfg(windows)]
    DxgiSharedHandle { handle: std::os::windows::io::OwnedHandle, layout: PlaneLayout, color: YuvColor },
    /// A Linux dmabuf of `fourcc` (a `DRM_FORMAT_*`) with `modifier`
    /// (`DRM_FORMAT_MOD_INVALID` for a layout only the driver knows), of
    /// `size` pixels, its planes in order. The descriptors stay open, and
    /// the producer doesn't write the memory again, while the frame lives.
    #[cfg(unix)]
    DmaBuf { fourcc: u32, modifier: u64, size: Size, planes: Vec<DmaBufPlane>, color: YuvColor },
    /// An `AHardwareBuffer`, retained by the frame.
    #[cfg(target_os = "android")]
    AndroidHardwareBuffer { buffer: NativeBuffer, color: YuvColor },
    /// An `OH_NativeBuffer`, retained by the frame.
    #[cfg(target_env = "ohos")]
    OhosNativeBuffer { buffer: NativeBuffer, color: YuvColor },
}

impl GpuImageSource for GpuFrame {}

/// One plane of an imported [`GpuFrame::DmaBuf`].
///
/// Unlike [`crate::export::DmaBufPlane`], which shares an exported ring slot's
/// descriptor across clones through [`crate::frame::SharedFd`], an imported
/// video frame owns its plane descriptors directly (`OwnedFd`) for the
/// lifetime of the enclosing [`GpuImage`](crate::gpu::GpuImage).
#[cfg(unix)]
#[derive(Debug)]
pub struct DmaBufPlane {
    pub fd: std::os::fd::OwnedFd,
    pub offset: u32,
    pub stride: u32,
}

/// One independently sampleable plane of a DRM video format.
#[cfg(unix)]
#[derive(Clone, Copy, Debug)]
pub struct DmaBufPlaneFormat {
    pub fourcc: u32,
    pub format: TextureFormat,
    pub opaque_alpha: bool,
}

#[cfg(unix)]
impl DmaBufPlaneFormat {
    /// NV12's interleaved chroma plane has half the frame's resolution.
    #[must_use]
    pub fn size(self, frame: Size) -> Size {
        if self.format == TextureFormat::Rg8Unorm {
            Size::new(frame.width.div_ceil(2), frame.height.div_ceil(2))
        } else {
            frame
        }
    }
}

/// The independently sampleable planes of a supported DRM video format.
#[cfg(unix)]
#[must_use]
pub fn dma_buf_plane_formats(fourcc: u32) -> Option<(PlaneLayout, &'static [DmaBufPlaneFormat])> {
    use TextureFormat::{Bgra8Unorm, R8Unorm, Rg8Unorm, Rgba8Unorm};
    const fn plane(code: [u8; 4], format: TextureFormat) -> DmaBufPlaneFormat {
        DmaBufPlaneFormat { fourcc: u32::from_le_bytes(code), format, opaque_alpha: code[0] == b'X' }
    }
    // DRM formats name channels from the most significant byte. AR24 stores blue first.
    Some(match &fourcc.to_le_bytes() {
        b"NV12" => (PlaneLayout::Nv12, const { &[plane(*b"R8  ", R8Unorm), plane(*b"GR88", Rg8Unorm)] }),
        b"AR24" => (PlaneLayout::Rgba, const { &[plane(*b"AR24", Bgra8Unorm)] }),
        b"XR24" => (PlaneLayout::Rgba, const { &[plane(*b"XR24", Bgra8Unorm)] }),
        b"AB24" => (PlaneLayout::Rgba, const { &[plane(*b"AB24", Rgba8Unorm)] }),
        b"XB24" => (PlaneLayout::Rgba, const { &[plane(*b"XB24", Rgba8Unorm)] }),
        _ => return None,
    })
}

/// Validates a dmabuf video frame for per-plane import.
///
/// # Errors
///
/// Empty frames and inconsistent plane counts are invalid. Unknown formats
/// and modifiers requiring auxiliary planes need a different import path.
#[cfg(unix)]
pub fn validate_dma_buf(
    fourcc: u32,
    modifier: u64,
    size: Size,
    plane_count: usize,
) -> Result<(PlaneLayout, &'static [DmaBufPlaneFormat]), GpuError> {
    if size.width == 0 || size.height == 0 {
        return Err(GpuError::invalid("an empty dmabuf video frame"));
    }
    let (layout, formats) = dma_buf_plane_formats(fourcc)
        .ok_or_else(|| GpuError::unsupported(format!("dmabufs of the fourcc {fourcc:#x}")))?;
    if plane_count > formats.len() && modifier != crate::export::DRM_FORMAT_MOD_LINEAR {
        return Err(GpuError::unsupported(format!("auxiliary dmabuf planes for modifier {modifier:#x}")));
    }
    if plane_count != formats.len() {
        return Err(GpuError::invalid(format!(
            "a dmabuf of {plane_count} planes for {fourcc:#x} (expected {})",
            formats.len()
        )));
    }
    Ok((layout, formats))
}

impl GpuFrame {
    /// The kind of frame, for messages.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match *self {
            #[cfg(target_vendor = "apple")]
            GpuFrame::CvPixelBuffer { .. } => "CVPixelBuffer",
            #[cfg(windows)]
            GpuFrame::DxgiSharedHandle { .. } => "DXGI shared handle",
            #[cfg(unix)]
            GpuFrame::DmaBuf { .. } => "dmabuf",
            #[cfg(target_os = "android")]
            GpuFrame::AndroidHardwareBuffer { .. } => "Android hardware buffer",
            #[cfg(target_env = "ohos")]
            GpuFrame::OhosNativeBuffer { .. } => "OpenHarmony native buffer",
        }
    }
}

/// One retained decoder buffer, released after the last GPU read.
#[cfg(any(target_vendor = "apple", target_os = "android", target_env = "ohos"))]
#[derive(Debug)]
pub struct NativeBuffer(std::ptr::NonNull<std::ffi::c_void>);

#[cfg(any(target_vendor = "apple", target_os = "android", target_env = "ohos"))]
#[expect(unsafe_code, reason = "ownership of a retained platform object")]
impl NativeBuffer {
    /// Takes ownership of one platform reference.
    ///
    /// # Safety
    /// The pointer must be a retained `CVPixelBuffer` on Apple platforms,
    /// `AHardwareBuffer` on Android, or `OH_NativeBuffer` on `OpenHarmony`.
    /// It must allow reads and release on any thread and stay immutable until
    /// the last consumer releases the frame.
    #[must_use]
    pub unsafe fn from_raw(buffer: std::ptr::NonNull<std::ffi::c_void>) -> Self {
        Self(buffer)
    }

    /// Borrows the platform buffer while this reference lives.
    #[must_use]
    pub fn as_ptr(&self) -> *mut std::ffi::c_void {
        self.0.as_ptr()
    }
}

#[cfg(any(target_vendor = "apple", target_os = "android", target_env = "ohos"))]
// SAFETY: from_raw requires thread-safe release and immutable storage.
#[expect(unsafe_code, reason = "the platform buffer is thread-safe")]
unsafe impl Send for NativeBuffer {}
#[cfg(any(target_vendor = "apple", target_os = "android", target_env = "ohos"))]
// SAFETY: shared references only permit reads.
#[expect(unsafe_code, reason = "the platform buffer is thread-safe")]
unsafe impl Sync for NativeBuffer {}

#[cfg(any(target_vendor = "apple", target_os = "android", target_env = "ohos"))]
impl Drop for NativeBuffer {
    fn drop(&mut self) {
        #[cfg(target_vendor = "apple")]
        // SAFETY: from_raw transferred exactly one retain.
        #[expect(unsafe_code, reason = "releasing a CoreFoundation object")]
        unsafe {
            apple::CFRelease(self.as_ptr());
        }
        #[cfg(target_os = "android")]
        android::release_hardware_buffer(self.as_ptr());
        #[cfg(target_env = "ohos")]
        ohos::unreference_native_buffer(self.as_ptr());
    }
}

/// The call that gives back a frame's `CVPixelBuffer`.
#[cfg(target_vendor = "apple")]
#[expect(unsafe_code, reason = "CoreFoundation's C API")]
mod apple {
    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        pub(super) fn CFRelease(cf: *mut std::ffi::c_void);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn auxiliary_planes_require_fallback_but_missing_color_planes_are_invalid() {
        let nv12 = |modifier, count| validate_dma_buf(u32::from_le_bytes(*b"NV12"), modifier, Size::new(5, 3), count);
        let gen12_mc_ccs = 0x0100_0000_0000_0007;
        assert!(
            matches!(nv12(gen12_mc_ccs, 4), Err(ref e) if matches!(e.kind(), crate::gpu::GpuErrorKind::Unsupported(_)))
        );
        assert!(
            matches!(nv12(gen12_mc_ccs, 1), Err(ref e) if matches!(e.kind(), crate::gpu::GpuErrorKind::Invalid(_)))
        );
        assert!(matches!(nv12(0, 4), Err(ref e) if matches!(e.kind(), crate::gpu::GpuErrorKind::Invalid(_))));
    }

    fn rgb(color: YuvColor, [y, u, v]: [u8; 3]) -> [f32; 3] {
        let sample = [f32::from(y) / 255.0, f32::from(u) / 255.0, f32::from(v) / 255.0, 1.0];
        color.to_rgb_rows().map(|row| row.iter().zip(sample).map(|(w, s)| w * s).sum())
    }

    fn assert_near(actual: [f32; 3], expected: [f32; 3]) {
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() < 0.01, "{actual:?} isn't near {expected:?}");
        }
    }

    #[test]
    fn limited_range_black_and_white_are_the_range_ends() {
        let color = YuvColor::default();
        assert_near(rgb(color, [16, 128, 128]), [0.0, 0.0, 0.0]);
        assert_near(rgb(color, [235, 128, 128]), [1.0, 1.0, 1.0]);
    }

    #[test]
    fn full_range_bt601_red_comes_back_red() {
        // JPEG's full-range BT.601 encoding of pure red.
        let color = YuvColor { matrix: YuvMatrix::Bt601, range: YuvRange::Full };
        assert_near(rgb(color, [76, 85, 255]), [1.0, 0.0, 0.0]);
    }

    #[test]
    fn limited_range_bt709_green_comes_back_green() {
        // BT.709's limited-range encoding of pure green.
        assert_near(rgb(YuvColor::default(), [173, 42, 26]), [0.0, 1.0, 0.0]);
    }
}
