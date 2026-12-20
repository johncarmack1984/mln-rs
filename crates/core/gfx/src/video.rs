//! Video frames: color spaces, plane layouts, and imported GPU planes for
//! [`Gpu::import_sampled_planes`](crate::gpu::Gpu::import_sampled_planes).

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
}

impl GpuImageSource for GpuFrame {}

impl GpuFrame {
    /// The kind of frame, for messages.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match *self {
            #[cfg(target_vendor = "apple")]
            GpuFrame::CvPixelBuffer { .. } => "CVPixelBuffer",
            #[cfg(windows)]
            GpuFrame::DxgiSharedHandle { .. } => "DXGI shared handle",
        }
    }
}

/// One retained decoder buffer, released after the last GPU read.
#[cfg(target_vendor = "apple")]
#[derive(Debug)]
pub struct NativeBuffer(std::ptr::NonNull<std::ffi::c_void>);

#[cfg(target_vendor = "apple")]
#[expect(unsafe_code, reason = "ownership of a retained platform object")]
impl NativeBuffer {
    /// Takes ownership of one platform reference.
    ///
    /// # Safety
    /// The pointer must be a retained `CVPixelBuffer` on Apple platforms.
    /// It must allow reads and release on any thread and stay immutable
    /// until the last consumer releases the frame.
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

#[cfg(target_vendor = "apple")]
// SAFETY: from_raw requires thread-safe release and immutable storage.
#[expect(unsafe_code, reason = "the platform buffer is thread-safe")]
unsafe impl Send for NativeBuffer {}
#[cfg(target_vendor = "apple")]
// SAFETY: shared references only permit reads.
#[expect(unsafe_code, reason = "the platform buffer is thread-safe")]
unsafe impl Sync for NativeBuffer {}

#[cfg(target_vendor = "apple")]
impl Drop for NativeBuffer {
    fn drop(&mut self) {
        // SAFETY: from_raw transferred exactly one retain.
        #[expect(unsafe_code, reason = "releasing a CoreFoundation object")]
        unsafe {
            apple::CFRelease(self.as_ptr());
        }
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
