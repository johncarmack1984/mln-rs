//! Maps [`mln_style::error::Error`] to the C API's `mln_status` codes.

pub(crate) use mln_style::error::{Error, ErrorKind};

use crate::generated::types::{
    MLN_STATUS_ALREADY_EXISTS, MLN_STATUS_BUSY, MLN_STATUS_CANCELLED, MLN_STATUS_INVALID_ARGUMENT,
    MLN_STATUS_INVALID_STATE, MLN_STATUS_NATIVE_ERROR, MLN_STATUS_NOT_FOUND, MLN_STATUS_TARGET_LOST,
    MLN_STATUS_UNSUPPORTED, MLN_STATUS_WRONG_THREAD, mln_status,
};

/// The `mln_status` that reports a failure of `kind`, never `MLN_STATUS_OK`.
pub(crate) const fn status(kind: ErrorKind) -> mln_status {
    match kind {
        ErrorKind::InvalidArgument => MLN_STATUS_INVALID_ARGUMENT,
        ErrorKind::InvalidState => MLN_STATUS_INVALID_STATE,
        ErrorKind::WrongThread => MLN_STATUS_WRONG_THREAD,
        ErrorKind::Unsupported => MLN_STATUS_UNSUPPORTED,
        ErrorKind::Failed => MLN_STATUS_NATIVE_ERROR,
        ErrorKind::Cancelled => MLN_STATUS_CANCELLED,
        ErrorKind::Busy => MLN_STATUS_BUSY,
        ErrorKind::TargetLost => MLN_STATUS_TARGET_LOST,
        ErrorKind::NotFound => MLN_STATUS_NOT_FOUND,
        ErrorKind::AlreadyExists => MLN_STATUS_ALREADY_EXISTS,
    }
}

/// The `mln_status` that reports `error`.
pub(crate) fn error_status(error: &Error) -> mln_status {
    status(error.kind())
}

/// Converts a graphics error into the shared core [`Error`].
#[cfg(any(backend_metal, backend_vulkan, backend_d3d12, backend_gl, backend_webgl, backend_webgpu))]
#[cold]
pub(crate) fn from_gfx(error: mln_gfx::Error) -> Error {
    let kind = match error.kind() {
        mln_gfx::ErrorKind::InvalidArgument => ErrorKind::InvalidArgument,
        mln_gfx::ErrorKind::InvalidState => ErrorKind::InvalidState,
        mln_gfx::ErrorKind::Unsupported => ErrorKind::Unsupported,
        mln_gfx::ErrorKind::Failed => ErrorKind::Failed,
        mln_gfx::ErrorKind::NotFound => ErrorKind::NotFound,
    };
    Error::new(kind, error.into_message())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_kind_maps_to_its_status() {
        let kinds = [
            (ErrorKind::InvalidArgument, MLN_STATUS_INVALID_ARGUMENT),
            (ErrorKind::InvalidState, MLN_STATUS_INVALID_STATE),
            (ErrorKind::WrongThread, MLN_STATUS_WRONG_THREAD),
            (ErrorKind::Unsupported, MLN_STATUS_UNSUPPORTED),
            (ErrorKind::Failed, MLN_STATUS_NATIVE_ERROR),
            (ErrorKind::Cancelled, MLN_STATUS_CANCELLED),
            (ErrorKind::Busy, MLN_STATUS_BUSY),
            (ErrorKind::TargetLost, MLN_STATUS_TARGET_LOST),
            (ErrorKind::NotFound, MLN_STATUS_NOT_FOUND),
            (ErrorKind::AlreadyExists, MLN_STATUS_ALREADY_EXISTS),
        ];
        for (kind, expected) in kinds {
            assert_eq!(status(kind), expected);
            assert_eq!(error_status(&Error::new(kind, "message")), expected);
        }
    }

    #[test]
    fn a_gfx_error_keeps_its_kind_and_message() {
        let error = from_gfx(mln_gfx::Error::unsupported("no Vulkan"));
        assert_eq!((error_status(&error), error.message()), (MLN_STATUS_UNSUPPORTED, "no Vulkan"));
    }
}
