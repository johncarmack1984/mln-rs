//! The error type of the library's fallible calls.
//!
//! An [`Error`] pairs an [`ErrorKind`], which callers branch on, with a
//! message for people. The kinds are maplibre-native-ffi's `mln_status`
//! values, so a C binding maps one to the other. Failures that callers handle
//! case by case have their own types instead, such as a style's load error or
//! a resource request's error.

use std::borrow::Cow;

/// What went wrong, as a caller would react to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, mln_wire::Wire)]
pub enum ErrorKind {
    /// An argument is invalid, such as malformed JSON or a value out of range.
    InvalidArgument,
    /// The call doesn't fit the current state, such as adding a layer to a
    /// style that hasn't loaded.
    InvalidState,
    /// The call ran on a thread other than the one the object belongs to.
    WrongThread,
    /// The platform, the build or the render target lacks the feature.
    Unsupported,
    /// The library or the platform hit an error, such as a malformed tile or
    /// a failed graphics driver call.
    Failed,
    /// The work stopped before it finished, such as when its owner went away.
    Cancelled,
    /// Another call is still using the same object.
    Busy,
    /// The render target can't be drawn to anymore.
    TargetLost,
    /// Nothing has the given ID.
    NotFound,
    /// Something already has the given ID.
    AlreadyExists,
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
    pub fn wrong_thread(message: impl Into<Cow<'static, str>>) -> Self {
        Error::new(ErrorKind::WrongThread, message)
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
    pub fn cancelled(message: impl Into<Cow<'static, str>>) -> Self {
        Error::new(ErrorKind::Cancelled, message)
    }

    #[cold]
    pub fn busy(message: impl Into<Cow<'static, str>>) -> Self {
        Error::new(ErrorKind::Busy, message)
    }

    #[cold]
    pub fn target_lost(message: impl Into<Cow<'static, str>>) -> Self {
        Error::new(ErrorKind::TargetLost, message)
    }

    #[cold]
    pub fn not_found(message: impl Into<Cow<'static, str>>) -> Self {
        Error::new(ErrorKind::NotFound, message)
    }

    #[cold]
    pub fn already_exists(message: impl Into<Cow<'static, str>>) -> Self {
        Error::new(ErrorKind::AlreadyExists, message)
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

impl mln_wire::Wire for Error {
    fn write(&self, writer: &mut mln_wire::Writer<'_>) {
        self.0.kind.write(writer);
        mln_wire::write_str(writer, &self.0.message);
    }

    fn read(reader: &mut mln_wire::Reader<'_>) -> Option<Self> {
        let kind = ErrorKind::read(reader)?;
        let message = String::read(reader)?;
        Some(Error::new(kind, message))
    }
}

/// What parsing an enum from its name fails with: the string names none of
/// the enum's values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[error("unknown enumeration value")]
pub struct ParseEnumError;
