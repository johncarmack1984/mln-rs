//! `base.h`: what the library reports about itself, and the disposal of
//! handles of every kind.

use crate::error::Error;
use crate::generated::types::{
    MLN_C_VERSION, MLN_OPEN_GL_CONTEXT_PROVIDER_FLAG_EGL, MLN_OPEN_GL_CONTEXT_PROVIDER_FLAG_WEB_GL,
    MLN_OPEN_GL_CONTEXT_PROVIDER_FLAG_WGL, mln_diagnostic, mln_library_capabilities,
    mln_open_gl_context_provider_flags, mln_status,
};
use crate::handles::{self, HandleKind};
use crate::{
    abi, acquired_frame, delivery, gesture, gpu_device, map, plugin_source, registry, render_session, resources,
    runtime, style_expression, texture, transforms,
};

/// `mln_c_version()`: the API epoch of the headers this library implements.
#[unsafe(no_mangle)]
pub(crate) extern "C" fn mln_c_version() -> u32 {
    MLN_C_VERSION
}

/// `mln_library_get_capabilities()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_library_get_capabilities(
    out_capabilities: *mut mln_library_capabilities,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, non_null(out_capabilities), {
        // SAFETY: the caller's contract.
        unsafe { abi::check_out_size(out_capabilities) }?;
        let capabilities = mln_library_capabilities {
            size: size_of::<mln_library_capabilities>() as u32,
            render_backends: gpu_device::supported_backend_mask(),
            open_gl_context_providers: open_gl_context_providers(),
        };
        // SAFETY: the caller's contract.
        unsafe { abi::write_sized(out_capabilities, &capabilities) }
    })
}

/// The OpenGL context platforms of this build: EGL on Linux, FreeBSD, macOS
/// (ANGLE), Android and `OpenHarmony`, WGL on Windows, and WebGL in a browser
/// build that draws with OpenGL.
fn open_gl_context_providers() -> mln_open_gl_context_provider_flags {
    if cfg!(all(target_family = "wasm", feature = "gl", not(feature = "webgpu"))) {
        MLN_OPEN_GL_CONTEXT_PROVIDER_FLAG_WEB_GL
    } else if cfg!(all(backend_gl, windows)) {
        MLN_OPEN_GL_CONTEXT_PROVIDER_FLAG_WGL
    } else if cfg!(all(backend_gl, unix)) {
        MLN_OPEN_GL_CONTEXT_PROVIDER_FLAG_EGL
    } else {
        0
    }
}

/// `mln_handle_dispose()`.
///
/// # Safety
///
/// `out_diagnostic` is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_handle_dispose(handle: u64, out_diagnostic: *mut mln_diagnostic) -> mln_status {
    export!(out_diagnostic, { dispose(handle, false) })
}

/// Disposes of the object that `handle` names, of whichever kind, as
/// `mln_handle_dispose()` does. With `keep_graphics`, a map keeps its attached
/// target's graphics objects until process exit, for a host's finalizers,
/// which can run after the host's graphics objects are gone.
pub(crate) fn dispose(handle: u64, keep_graphics: bool) -> Result<(), Error> {
    if handle == handles::NULL {
        return Ok(());
    }
    let Some(kind) = HandleKind::of(handle) else {
        return Err(Error::invalid_argument(format!("{handle:#x} is not a handle")));
    };
    match kind {
        HandleKind::Runtime => runtime::dispose(handle),
        HandleKind::Map => map::dispose(handle, keep_graphics),
        HandleKind::ResourceRequest => resources::dispose(handle),
        HandleKind::ResourceTransformRequest => transforms::dispose(handle),
        HandleKind::AcquiredFrame => acquired_frame::dispose(handle),
        HandleKind::RenderFrameBatch => render_session::dispose_batch(handle),
        HandleKind::DeliveryQueue => delivery::dispose(handle),
        HandleKind::StyleExpression => style_expression::dispose(handle),
        HandleKind::GpuDevice => gpu_device::dispose(handle),
        HandleKind::GestureRecognizer => gesture::dispose(handle),
        HandleKind::RegistryBuilder => registry::dispose_builder(handle),
        HandleKind::Registry => registry::dispose(handle),
        HandleKind::TileRequest => plugin_source::dispose_request(handle),
        HandleKind::GpuTexture => texture::dispose(handle),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::generated::types::{MLN_STATUS_INVALID_ARGUMENT, MLN_STATUS_OK};

    /// Disposes of `handle` through `mln_handle_dispose()`, which must
    /// succeed.
    #[track_caller]
    pub(crate) fn dispose(handle: u64) {
        // SAFETY: a null diagnostic.
        assert_eq!(unsafe { mln_handle_dispose(handle, core::ptr::null_mut()) }, MLN_STATUS_OK);
    }

    /// What `mln_library_get_capabilities()` reports, which must succeed.
    #[track_caller]
    pub(crate) fn library_capabilities() -> mln_library_capabilities {
        let mut capabilities = render_session::tests::sized::<mln_library_capabilities>();
        // SAFETY: a local output, and a null diagnostic.
        let status = unsafe { mln_library_get_capabilities(&raw mut capabilities, core::ptr::null_mut()) };
        assert_eq!(status, MLN_STATUS_OK);
        capabilities
    }

    #[test]
    fn each_platform_has_one_open_gl_provider() {
        let expected = if cfg!(all(backend_gl, windows)) {
            MLN_OPEN_GL_CONTEXT_PROVIDER_FLAG_WGL
        } else if cfg!(all(backend_gl, unix)) {
            MLN_OPEN_GL_CONTEXT_PROVIDER_FLAG_EGL
        } else {
            0
        };
        assert_eq!(library_capabilities().open_gl_context_providers, expected);
    }

    #[test]
    fn disposal_accepts_the_null_handle_and_rejects_what_is_no_handle() {
        let cases = [
            (handles::NULL, MLN_STATUS_OK),
            (0xFF00_0000_0000_0001, MLN_STATUS_INVALID_ARGUMENT),
            // A kind of handle that the library never issued.
            ((HandleKind::StyleExpression as u64) << 56 | 0xF_FFFF_FFFF, MLN_STATUS_INVALID_ARGUMENT),
        ];
        for (handle, expected) in cases {
            // SAFETY: a null diagnostic.
            assert_eq!(unsafe { mln_handle_dispose(handle, core::ptr::null_mut()) }, expected, "{handle:#x}");
        }
    }

    #[test]
    fn a_disposed_handle_can_be_disposed_again() {
        let json = "1";
        let text = crate::generated::types::mln_buffer_view { data: json.as_ptr().cast(), size: json.len() };
        let mut expression = handles::NULL;
        // SAFETY: locals that outlive the call, and a null diagnostic.
        let status = unsafe {
            style_expression::mln_style_expression_create(
                text,
                core::ptr::null(),
                &raw mut expression,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(status, MLN_STATUS_OK);
        dispose(expression);
        dispose(expression);
    }
}
