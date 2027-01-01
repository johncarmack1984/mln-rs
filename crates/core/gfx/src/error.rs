//! The error of the calls that make devices and render targets.
//!
//! An [`Error`] pairs an [`ErrorKind`], which callers branch on, with a
//! message for people. The [`Gpu`](crate::gpu::Gpu) calls fail with
//! [`GpuError`](crate::gpu::GpuError) instead.

use std::borrow::Cow;

/// What went wrong, as a caller would react to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ErrorKind {
    /// An argument is invalid, such as a size the device can't make.
    InvalidArgument,
    /// The call doesn't fit the current state, such as a read before the
    /// first frame.
    InvalidState,
    /// The platform, the build or the render target lacks the feature.
    Unsupported,
    /// The platform or the graphics driver failed.
    Failed,
    /// Nothing matches what the call names, such as a device on a GPU the
    /// host doesn't have.
    NotFound,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ErrorInner {
    kind: ErrorKind,
    message: Cow<'static, str>,
}

/// A failed call: its [`ErrorKind`] and a message that says what failed.
///
/// Boxed so `Result<(), Error>` is one pointer wide.
#[derive(Clone, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[error("{}", .0.message)]
pub struct Error(Box<ErrorInner>);

impl Error {
    #[cold]
    #[inline(never)]
    fn boxed(kind: ErrorKind, message: Cow<'static, str>) -> Self {
        Error(Box::new(ErrorInner { kind, message }))
    }

    #[cold]
    pub fn new(kind: ErrorKind, message: impl Into<Cow<'static, str>>) -> Self {
        Error::boxed(kind, message.into())
    }

    #[cold]
    pub fn invalid_argument(message: impl Into<Cow<'static, str>>) -> Self {
        Error::new(ErrorKind::InvalidArgument, message)
    }

    #[cold]
    pub fn invalid_state(message: impl Into<Cow<'static, str>>) -> Self {
        Error::new(ErrorKind::InvalidState, message)
    }

    #[cold]
    pub fn unsupported(message: impl Into<Cow<'static, str>>) -> Self {
        Error::new(ErrorKind::Unsupported, message)
    }

    #[cold]
    pub fn failed(message: impl Into<Cow<'static, str>>) -> Self {
        Error::new(ErrorKind::Failed, message)
    }

    #[cold]
    pub fn not_found(message: impl Into<Cow<'static, str>>) -> Self {
        Error::new(ErrorKind::NotFound, message)
    }

    /// What went wrong.
    #[must_use]
    pub fn kind(&self) -> ErrorKind {
        self.0.kind
    }

    /// The diagnostic message.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.0.message
    }

    /// Consumes the error and returns its owned message.
    #[must_use]
    pub fn into_message(self) -> String {
        self.0.message.into_owned()
    }
}
