// Video frames in dmabufs as GL textures: each plane becomes an EGLImage of
// a one- or two-channel DRM format (EGL_EXT_image_dma_buf_import, with
// _modifiers for tiled memory), bound to `GL_TEXTURE_2D`.

use std::ffi::c_void;
use std::os::fd::AsRawFd as _;

use glow::HasContext as _;
use khronos_egl as egl;
use mln_gfx::Size;
use mln_gfx::gpu::GpuError;
use mln_gfx::video::DmaBufPlane;

use crate::device::Device;
use crate::egl::Egl;
use crate::types::Gl;

type CreateImage =
    unsafe extern "system" fn(*mut c_void, *mut c_void, egl::Enum, *mut c_void, *const egl::Int) -> *mut c_void;
type DestroyImage = unsafe extern "system" fn(*mut c_void, *mut c_void) -> egl::Boolean;
type ImageTargetTexture = unsafe extern "system" fn(u32, *mut c_void);
type QueryDmaBufModifiers = unsafe extern "system" fn(
    *mut c_void,
    egl::Int,
    egl::Int,
    *mut u64,
    *mut egl::Boolean,
    *mut egl::Int,
) -> egl::Boolean;

// EGL_KHR_image_base & EGL_EXT_image_dma_buf_import(_modifiers).
const IMAGE_PRESERVED: egl::Int = 0x30D2;
const LINUX_DMA_BUF: egl::Enum = 0x3270;
const LINUX_DRM_FOURCC: egl::Int = 0x3271;
const PLANE0_FD: egl::Int = 0x3272;
const PLANE0_OFFSET: egl::Int = 0x3273;
const PLANE0_PITCH: egl::Int = 0x3274;
const PLANE0_MODIFIER_LO: egl::Int = 0x3443;
const PLANE0_MODIFIER_HI: egl::Int = 0x3444;

const DRM_FORMAT_MOD_INVALID: u64 = 0x00ff_ffff_ffff_ffff;

/// GL reports errors in arbitrary order. Allocation failure is retryable
/// even when another error flag is also set.
pub(crate) fn texture_error(errors: impl Iterator<Item = u32>) -> Option<GpuError> {
    let error = errors.max_by_key(|&e| e == glow::OUT_OF_MEMORY)?;
    let message = format!("importing a dmabuf texture: OpenGL error {error:#x}");
    Some(if error == glow::OUT_OF_MEMORY { GpuError::OutOfMemory(message) } else { GpuError::Unsupported(message) })
}

/// Owned `EGLImageKHR` handle; destroyed on drop. Per `EGL_KHR_image_base`
/// §2.5.2, any bound GL texture sibling retains its backing storage until deleted.
pub(crate) struct EglImage {
    images: DmaBufImages,
    raw: *mut c_void,
}

impl EglImage {
    /// Binds this image to the currently bound `GL_TEXTURE_2D`.
    ///
    /// # Safety
    /// The display's context is current with a texture bound to `GL_TEXTURE_2D`.
    pub(crate) unsafe fn bind(&self) {
        // SAFETY: caller's contract; `self.raw` belongs to `self.images.display`.
        unsafe { (self.images.image_target_texture)(glow::TEXTURE_2D, self.raw) };
    }
}

impl Drop for EglImage {
    fn drop(&mut self) {
        // SAFETY: `self.raw` belongs to `self.images.display` and is owned here.
        unsafe { (self.images.destroy_image)(self.images.display, self.raw) };
    }
}

/// The display's `EGLImage` functions for dmabufs and `glEGLImageTargetTexture2DOES`.
#[derive(Clone, Copy)]
pub(crate) struct DmaBufImages {
    egl: &'static Egl,
    display: *mut c_void,
    create_image: CreateImage,
    destroy_image: DestroyImage,
    image_target_texture: ImageTargetTexture,
    /// `eglQueryDmaBufModifiersEXT` when `EGL_EXT_image_dma_buf_import_modifiers`
    /// is advertised; `None` when only implicit-layout imports are supported.
    query_modifiers: Option<QueryDmaBufModifiers>,
}

impl DmaBufImages {
    /// Loads dmabuf image functions for `device`'s display (or the current
    /// context's display), or `None` without `GL_OES_EGL_image` and dmabuf EGL
    /// extensions.
    pub(crate) fn load(gl: &Gl, device: Option<&Device>) -> Option<DmaBufImages> {
        if !gl.supported_extensions().contains("GL_OES_EGL_image") {
            return None;
        }
        let (egl, display): (&'static Egl, egl::Display) = if let Some(device) = device {
            device.display()
        } else {
            let egl = crate::egl::library().ok()?;
            (egl, egl.get_current_display()?)
        };
        let extensions = egl.query_string(Some(display), egl::EXTENSIONS).ok()?.to_string_lossy().into_owned();
        let has = |name: &str| extensions.split(' ').any(|extension| extension == name);
        if !has("EGL_KHR_image_base") || !has("EGL_EXT_image_dma_buf_import") {
            return None;
        }
        let lookup = |name: &str| egl.get_proc_address(name).map(|f| f as *const c_void);
        // SAFETY: each function pointer matches its extension's C signature.
        unsafe {
            let query_modifiers = has("EGL_EXT_image_dma_buf_import_modifiers")
                .then(|| lookup("eglQueryDmaBufModifiersEXT"))
                .flatten()
                .map(|p| std::mem::transmute::<*const c_void, QueryDmaBufModifiers>(p));
            Some(DmaBufImages {
                egl,
                display: display.as_ptr(),
                create_image: std::mem::transmute::<*const c_void, CreateImage>(lookup("eglCreateImageKHR")?),
                destroy_image: std::mem::transmute::<*const c_void, DestroyImage>(lookup("eglDestroyImageKHR")?),
                image_target_texture: std::mem::transmute::<*const c_void, ImageTargetTexture>(lookup(
                    "glEGLImageTargetTexture2DOES",
                )?),
                query_modifiers,
            })
        }
    }

    /// Whether every plane format of `fourcc` can be imported with `modifier`
    /// and bound to `GL_TEXTURE_2D` (i.e. not `external_only`).
    pub(crate) fn supports_format(self, fourcc: u32, modifier: u64) -> bool {
        let Some((_, formats)) = mln_gfx::video::dma_buf_plane_formats(fourcc) else { return false };
        if modifier == DRM_FORMAT_MOD_INVALID {
            return true;
        }
        let Some(query) = self.query_modifiers else { return false };
        let dpy = self.display;
        formats.iter().all(|plane| {
            let fmt = plane.fourcc as egl::Int;
            let mut count = 0;
            // SAFETY: querying modifier count with null output buffers.
            let ok = unsafe { query(dpy, fmt, 0, std::ptr::null_mut(), std::ptr::null_mut(), &raw mut count) };
            if ok != egl::TRUE || count <= 0 {
                return false;
            }
            let (mut mods, mut ext, mut n) = (vec![0u64; count as usize], vec![egl::TRUE; count as usize], 0);
            // SAFETY: output buffers hold `count` entries.
            let ok = unsafe { query(dpy, fmt, count, mods.as_mut_ptr(), ext.as_mut_ptr(), &raw mut n) };
            ok == egl::TRUE
                && (0..(n.max(0) as usize).min(mods.len())).any(|i| mods[i] == modifier && ext[i] == egl::FALSE)
        })
    }

    /// Creates an owned `EGLImage` for `plane` of `size` texels (`format`, `modifier`).
    pub(crate) fn create(
        self,
        plane: &DmaBufPlane,
        format: u32,
        modifier: u64,
        size: Size,
    ) -> Result<EglImage, GpuError> {
        let Size { width, height } = size;
        let pairs = [
            [egl::WIDTH, width as egl::Int],
            [egl::HEIGHT, height as egl::Int],
            [LINUX_DRM_FOURCC, format as egl::Int],
            [PLANE0_FD, plane.fd.as_raw_fd()],
            [PLANE0_OFFSET, plane.offset as egl::Int],
            [PLANE0_PITCH, plane.stride as egl::Int],
            [IMAGE_PRESERVED, egl::TRUE as egl::Int],
        ];
        let mut attrs: Vec<egl::Int> = pairs.into_iter().flatten().collect();
        if modifier != DRM_FORMAT_MOD_INVALID {
            if self.query_modifiers.is_none() {
                return Err(GpuError::Unsupported(format!("dmabufs with the modifier {modifier:#x}")));
            }
            attrs.extend([
                PLANE0_MODIFIER_LO,
                (modifier & 0xffff_ffff) as egl::Int,
                PLANE0_MODIFIER_HI,
                (modifier >> 32) as egl::Int,
            ]);
        }
        attrs.push(egl::NONE);
        // SAFETY: attributes are EGL_NONE-terminated and reference an open dmabuf.
        let raw = unsafe {
            (self.create_image)(self.display, std::ptr::null_mut(), LINUX_DMA_BUF, std::ptr::null_mut(), attrs.as_ptr())
        };
        if raw.is_null() {
            let error = self.egl.get_error();
            let message = format!(
                "importing a {width}x{height} dmabuf plane of {format:#x} with the modifier {modifier:#x}: {error:?}"
            );
            return Err(match error {
                Some(egl::Error::BadAlloc) => GpuError::OutOfMemory(message),
                _ => GpuError::Unsupported(message),
            });
        }
        Ok(EglImage { images: self, raw })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocation_failure_does_not_rule_out_future_imports() {
        let errors = [glow::INVALID_OPERATION, glow::OUT_OF_MEMORY, glow::INVALID_VALUE];
        assert!(matches!(texture_error(errors.into_iter()), Some(GpuError::OutOfMemory(_))));
        assert!(matches!(texture_error([glow::INVALID_OPERATION].into_iter()), Some(GpuError::Unsupported(_))));
    }
}
