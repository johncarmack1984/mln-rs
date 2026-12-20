// Video frames in platform buffers as `GL_TEXTURE_EXTERNAL_OES` textures,
// through EGLImages: Android hardware buffers (EGL_ANDROID_get_native_client_buffer
// and EGL_ANDROID_image_native_buffer). An external texture samples a YUV buffer
// as RGB, converted as the driver knows the buffer's format, and the video
// frame shader samples it with `samplerExternalOES`
// (GL_OES_EGL_image_external_essl3). The functions are looked up at run time,
// as exported_target/hardware_buffer.rs looks them up.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::OnceLock;

use glow::HasContext;
use khronos_egl as egl;
use mln_gfx::gpu::GpuError;

use crate::state::{State, TEXTURE_EXTERNAL_OES};
use crate::types::{Gl, TextureID};

/// `EGL_IMAGE_PRESERVED_KHR`.
const IMAGE_PRESERVED: egl::Int = 0x30D2;

type CreateImage =
    unsafe extern "system" fn(*mut c_void, *mut c_void, egl::Enum, *mut c_void, *const egl::Int) -> *mut c_void;
type DestroyImage = unsafe extern "system" fn(*mut c_void, *mut c_void) -> egl::Boolean;
type ImageTargetTexture = unsafe extern "system" fn(u32, *mut c_void);

/// The `EGLImage` entry points shared by platform video frame imports
/// (`EGL_KHR_image_base` and `GL_OES_EGL_image`).
struct EglImageFunctions {
    create_image: CreateImage,
    destroy_image: DestroyImage,
    image_target_texture: ImageTargetTexture,
}

impl EglImageFunctions {
    /// Loads the process's `EGLImage` functions once, or returns why EGL has none.
    fn load() -> Result<&'static EglImageFunctions, String> {
        static FUNCTIONS: OnceLock<Result<EglImageFunctions, String>> = OnceLock::new();
        FUNCTIONS
            .get_or_init(|| {
                let egl = crate::egl::library()?;
                let lookup = |name: &str| {
                    egl.get_proc_address(name)
                        .map(|function| function as *const c_void)
                        .ok_or_else(|| format!("EGL has no {name}"))
                };
                // SAFETY: each function has its extension's type.
                unsafe {
                    Ok(EglImageFunctions {
                        create_image: std::mem::transmute::<*const c_void, CreateImage>(lookup("eglCreateImageKHR")?),
                        destroy_image: std::mem::transmute::<*const c_void, DestroyImage>(lookup(
                            "eglDestroyImageKHR",
                        )?),
                        image_target_texture: std::mem::transmute::<*const c_void, ImageTargetTexture>(lookup(
                            "glEGLImageTargetTexture2DOES",
                        )?),
                    })
                }
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    /// Creates an `EGLImageKHR` on `display` for `target` and `buffer` with
    /// `EGL_NONE`-terminated `attributes`.
    ///
    /// # Safety
    /// `display` is live, `attributes` is terminated by `EGL_NONE`, and `buffer`
    /// satisfies `target`'s extension contract.
    unsafe fn create(
        &self,
        display: egl::Display,
        target: egl::Enum,
        buffer: *mut c_void,
        attributes: &[egl::Int],
    ) -> Option<EglImage> {
        // SAFETY: the caller's contract.
        let image =
            unsafe { (self.create_image)(display.as_ptr(), std::ptr::null_mut(), target, buffer, attributes.as_ptr()) };
        Some(EglImage { display: display.as_ptr(), image: NonNull::new(image)?, destroy: self.destroy_image })
    }

    /// Attaches `image` to the texture currently bound to `target`.
    ///
    /// # Safety
    /// The display's context is current with a live texture bound to `target`.
    unsafe fn bind_texture_target(&self, target: u32, image: &EglImage) {
        // SAFETY: the caller's contract.
        unsafe { (self.image_target_texture)(target, image.image.as_ptr()) };
    }
}

/// An owned `EGLImageKHR`, destroyed when dropped: the textures over it keep
/// its storage.
struct EglImage {
    display: *mut c_void,
    image: NonNull<c_void>,
    destroy: DestroyImage,
}

impl Drop for EglImage {
    fn drop(&mut self) {
        // SAFETY: the image belongs to `self.display` and is owned solely by `self`.
        unsafe { (self.destroy)(self.display, self.image.as_ptr()) };
    }
}

/// What an import checks first: the external sampler, the current
/// display's `extensions`, and the functions. Returns the display and the
/// functions.
fn prepare(
    gl: &Gl,
    extensions: &[&str],
    unsupported: impl Fn(String) -> GpuError,
) -> Result<(egl::Display, &'static EglImageFunctions), GpuError> {
    if !gl.supported_extensions().contains("GL_OES_EGL_image_external_essl3") {
        return Err(unsupported("OpenGL ES has no GL_OES_EGL_image_external_essl3".to_owned()));
    }
    let functions = EglImageFunctions::load().map_err(&unsupported)?;
    let egl = crate::egl::library().map_err(&unsupported)?;
    let display = egl.get_current_display().ok_or_else(|| unsupported("no EGL display is current".to_owned()))?;
    let available = egl.query_string(Some(display), egl::EXTENSIONS).map_err(|error| unsupported(error.to_string()))?;
    let available = available.to_string_lossy();
    for extension in extensions {
        if !available.split(' ').any(|name| name == *extension) {
            return Err(unsupported(format!("EGL has no {extension}")));
        }
    }
    Ok((display, functions))
}

/// An external texture over `image`, bound to unit 0's external target through
/// `state`. Call it with the context current.
fn external_texture(
    gl: &Gl,
    state: &mut State,
    image: &EglImage,
    functions: &EglImageFunctions,
) -> Result<TextureID, GpuError> {
    crate::gpu::video_texture(gl, state, |state, texture| {
        state.activate_external_texture(gl, 0, Some(texture));
        // SAFETY: the external texture is bound and the image is live.
        unsafe { functions.bind_texture_target(TEXTURE_EXTERNAL_OES, image) };
    })
}

#[cfg(target_os = "android")]
pub(crate) use android::import;

#[cfg(target_os = "android")]
mod android {
    use std::ffi::c_void;
    use std::sync::OnceLock;

    use khronos_egl as egl;
    use mln_gfx::Size;
    use mln_gfx::gpu::GpuError;

    use super::{IMAGE_PRESERVED, external_texture, prepare};
    use crate::state::State;
    use crate::types::{Gl, TextureID};

    /// `EGL_NATIVE_BUFFER_ANDROID`.
    const NATIVE_BUFFER_ANDROID: egl::Enum = 0x3140;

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

    type Describe = unsafe extern "C" fn(*const c_void, *mut Desc);
    type GetNativeClientBuffer = unsafe extern "system" fn(*const c_void) -> *mut c_void;

    /// What describes hardware buffers and makes EGL's client buffers of
    /// them.
    struct Functions {
        describe: Describe,
        client_buffer: GetNativeClientBuffer,
    }

    /// The functions, or why there are none: before API level 26, or an EGL
    /// without the extension. libnativewindow stays loaded for the rest of
    /// the process.
    fn functions() -> Result<&'static Functions, String> {
        static FUNCTIONS: OnceLock<Result<Functions, String>> = OnceLock::new();
        FUNCTIONS
            .get_or_init(|| {
                let egl = crate::egl::library()?;
                let client_buffer = egl
                    .get_proc_address("eglGetNativeClientBufferANDROID")
                    .ok_or("EGL has no eglGetNativeClientBufferANDROID")?;
                // SAFETY: libnativewindow is a system library, whose
                // initializers any process may run, and each function has
                // its extension's or the NDK's type.
                unsafe {
                    let library = libloading::Library::new("libnativewindow.so").map_err(|error| error.to_string())?;
                    let describe: Describe =
                        *library.get(b"AHardwareBuffer_describe\0").map_err(|error| error.to_string())?;
                    std::mem::forget(library);
                    Ok(Functions {
                        describe,
                        client_buffer: std::mem::transmute::<extern "system" fn(), GetNativeClientBuffer>(
                            client_buffer,
                        ),
                    })
                }
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    fn unsupported(why: impl std::fmt::Display) -> GpuError {
        GpuError::Unsupported(format!("importing Android hardware buffer video frames: {why}"))
    }

    /// Binds the hardware buffer to an external texture in the current context.
    pub(crate) fn import(gl: &Gl, state: &mut State, buffer: *mut c_void) -> Result<(TextureID, Size), GpuError> {
        let extensions = ["EGL_ANDROID_image_native_buffer", "EGL_ANDROID_get_native_client_buffer"];
        let (display, images) = prepare(gl, &extensions, unsupported)?;
        let functions = functions().map_err(unsupported)?;
        let mut desc = Desc::default();
        // SAFETY: the frame's buffer, which it holds a reference on.
        let client = unsafe {
            (functions.describe)(buffer, &raw mut desc);
            (functions.client_buffer)(buffer)
        };
        if client.is_null() {
            return Err(unsupported("EGL has no client buffer of the hardware buffer"));
        }
        let attributes = [IMAGE_PRESERVED, egl::TRUE as egl::Int, egl::NONE];
        // SAFETY: the client buffer of the live hardware buffer, which the
        // image takes a reference to.
        let Some(image) = (unsafe { images.create(display, NATIVE_BUFFER_ANDROID, client, &attributes) }) else {
            let error = crate::egl::library().map_err(unsupported)?.get_error();
            return Err(crate::gpu::image_error(
                error,
                format!("importing an Android hardware buffer of format {:#x}: {error:?}", desc.format),
            ));
        };
        let texture = external_texture(gl, state, &image, images)?;
        Ok((texture, Size::new(desc.width, desc.height)))
    }
}
