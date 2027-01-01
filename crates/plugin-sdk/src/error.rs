//! Status codes and diagnostic errors returned by plugin host calls.

use core::fmt;
use std::borrow::Cow;

/// Status code returned by host calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    InvalidArgument,
    InvalidState,
    WrongThread,
    Unsupported,
    NativeError,
    Cancelled,
    Busy,
    TargetLost,
    NotFound,
    AlreadyExists,
    Other(i32),
}

impl fmt::Display for Status {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument => f.write_str("InvalidArgument"),
            Self::InvalidState => f.write_str("InvalidState"),
            Self::WrongThread => f.write_str("WrongThread"),
            Self::Unsupported => f.write_str("Unsupported"),
            Self::NativeError => f.write_str("NativeError"),
            Self::Cancelled => f.write_str("Cancelled"),
            Self::Busy => f.write_str("Busy"),
            Self::TargetLost => f.write_str("TargetLost"),
            Self::NotFound => f.write_str("NotFound"),
            Self::AlreadyExists => f.write_str("AlreadyExists"),
            Self::Other(code) => write!(f, "Other({code})"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ErrorInner {
    status: Status,
    message: Cow<'static, str>,
}

/// Error returned by plugin host calls, with an optional diagnostic message.
///
/// Boxed so `Result<(), Error>` is one pointer wide.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(Box<ErrorInner>);

impl Error {
    #[cold]
    #[inline(never)]
    fn boxed(status: Status, message: Cow<'static, str>) -> Self {
        Self(Box::new(ErrorInner { status, message }))
    }

    #[cold]
    #[must_use]
    pub fn new(status: Status, message: impl Into<Cow<'static, str>>) -> Self {
        Self::boxed(status, message.into())
    }

    #[cold]
    #[must_use]
    pub fn invalid_argument(message: impl Into<Cow<'static, str>>) -> Self {
        Self::new(Status::InvalidArgument, message)
    }

    #[cold]
    #[must_use]
    pub fn invalid_state(message: impl Into<Cow<'static, str>>) -> Self {
        Self::new(Status::InvalidState, message)
    }

    #[cold]
    #[must_use]
    pub fn unsupported(message: impl Into<Cow<'static, str>>) -> Self {
        Self::new(Status::Unsupported, message)
    }

    #[cold]
    #[must_use]
    pub fn not_found(message: impl Into<Cow<'static, str>>) -> Self {
        Self::new(Status::NotFound, message)
    }

    #[cold]
    #[must_use]
    pub fn already_exists(message: impl Into<Cow<'static, str>>) -> Self {
        Self::new(Status::AlreadyExists, message)
    }

    #[cold]
    #[must_use]
    pub fn native(message: impl Into<Cow<'static, str>>) -> Self {
        Self::new(Status::NativeError, message)
    }

    #[must_use]
    pub fn status(&self) -> Status {
        self.0.status
    }

    #[must_use]
    pub fn message(&self) -> &str {
        &self.0.message
    }

    #[must_use]
    pub fn into_message(self) -> String {
        self.0.message.into_owned()
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.message.is_empty() {
            write!(f, "{}", self.0.status)
        } else {
            write!(f, "{}: {}", self.0.status, self.0.message)
        }
    }
}

impl std::error::Error for Error {}

/// Result alias using [`Error`].
pub type Result<T> = std::result::Result<T, Error>;
