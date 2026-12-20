use std::sync::Arc;

use crate::storage::chrono::Timestamp;

/// A shared response body, as bytes.
pub type Data = Arc<Vec<u8>>;

/// What made a resource request fail.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Reason {
    NotFound = 2,
    Server = 3,
    Connection = 4,
    RateLimit = 5,
    #[default]
    Other = 6,
}

impl Reason {
    /// Whether the network requests the resource again after this failure,
    /// so that its requester may yet get an answer.
    pub(crate) fn retries(self) -> bool {
        match self {
            Reason::Server | Reason::Connection | Reason::RateLimit => true,
            Reason::NotFound | Reason::Other => false,
        }
    }
}

/// Why a resource request failed.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct ResourceError {
    pub reason: Reason,
    /// An error message from the request handler, e.g. a server message or a
    /// system message informing the user about the reason for the failure.
    pub message: String,
    pub(crate) retry_after: Option<Timestamp>,
}

impl ResourceError {
    pub fn new(reason: Reason, message: impl Into<String>) -> Self {
        ResourceError { reason, message: message.into(), retry_after: None }
    }

    pub fn with_retry_after(reason: Reason, message: impl Into<String>, retry_after: Option<Timestamp>) -> Self {
        ResourceError { reason, message: message.into(), retry_after }
    }
}

/// What a resource request resolved to.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ResponseBody {
    /// A body of bytes.
    Data(Data),
    /// A successful empty response (e.g., 204 No Content).
    #[default]
    NoContent,
    /// A tile that the tileset or archive does not contain (e.g., 404 on a tile).
    AbsentTile,
    /// A 304 Not Modified confirming the requester's prior copy is still current.
    NotModified,
    /// The request failed.
    Error(Box<ResourceError>),
}

/// The answer to a request. A clone copies metadata and shares the body bytes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Response {
    pub body: ResponseBody,
    pub modified: Option<Timestamp>,
    pub etag: Option<String>,
    /// How the data may be cached and reused. A response that never expires,
    /// as a local file's, has the default rules.
    pub caching: Caching,
    /// The response must not be stored in caches.
    pub no_store: bool,

    /// The size in bytes of the whole resource on a ranged read, when the
    /// source knows it: the total of a ranged response's `Content-Range`, or a
    /// local file or asset's size. Cached and unranged responses leave it
    /// unset.
    pub total_size: Option<u64>,
}

impl Response {
    /// An empty successful response (`NoContent`) with default caching metadata.
    #[must_use]
    pub fn no_content() -> Self {
        Self::default()
    }

    /// A successful response carrying `data`.
    #[must_use]
    pub fn ok(data: Data) -> Self {
        Response { body: ResponseBody::Data(data), ..Self::default() }
    }

    /// The answer for a tile that the tileset or archive doesn't have.
    #[must_use]
    pub fn absent_tile() -> Self {
        Response { body: ResponseBody::AbsentTile, ..Self::default() }
    }

    /// A 304 Not Modified answer.
    #[must_use]
    pub fn not_modified() -> Self {
        Response { body: ResponseBody::NotModified, ..Self::default() }
    }

    /// A failed answer.
    #[must_use]
    pub fn error(error: ResourceError) -> Self {
        Response { body: ResponseBody::Error(Box::new(error)), ..Self::default() }
    }

    /// A failed answer with `Reason::NotFound`.
    #[must_use]
    pub fn not_found(message: impl Into<String>) -> Self {
        Self::error(ResourceError::new(Reason::NotFound, message))
    }

    /// The response body bytes, if this is [`ResponseBody::Data`].
    #[must_use]
    pub fn data(&self) -> Option<&Data> {
        match &self.body {
            ResponseBody::Data(data) => Some(data),
            _ => None,
        }
    }

    /// The error, if this is [`ResponseBody::Error`].
    #[must_use]
    pub fn error_ref(&self) -> Option<&ResourceError> {
        match &self.body {
            ResponseBody::Error(error) => Some(error),
            _ => None,
        }
    }

    #[must_use]
    pub fn is_error(&self) -> bool {
        matches!(self.body, ResponseBody::Error(_))
    }

    #[must_use]
    pub fn is_not_modified(&self) -> bool {
        matches!(self.body, ResponseBody::NotModified)
    }

    #[must_use]
    pub fn is_no_content(&self) -> bool {
        matches!(self.body, ResponseBody::NoContent)
    }

    #[must_use]
    pub fn is_absent_tile(&self) -> bool {
        matches!(self.body, ResponseBody::AbsentTile)
    }
}

/// How a copy of a resource may be reused (RFC 9111): when it stops being
/// fresh, and whether it may be used once it is stale.
///
/// The map accepts a stale copy of any age, as RFC 9111 §5.2.1.2 lets a
/// client (`max-stale` without a value): it shows the copy while it
/// revalidates, and while the server can't be reached. Only the server can
/// forbid that, with `must-revalidate` or `no-cache`. Its
/// `stale-while-revalidate` and `stale-if-error` (RFC 5861) permit what the
/// map accepts anyway, so they aren't read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Caching {
    /// When it stops being fresh; `None` if it never does.
    pub expires: Option<Timestamp>,
    /// Once stale, it may not be used until it revalidates, not even while
    /// the server can't be reached.
    pub must_revalidate: bool,
}

impl Caching {
    /// Whether the copy is fresh at `now`: it may be used without asking the
    /// server.
    #[must_use]
    pub fn is_fresh(&self, now: Timestamp) -> bool {
        self.expires.is_none_or(|expires| expires > now)
    }

    /// Whether the copy may be used at `now`: it is fresh, or it may be used
    /// stale.
    #[must_use]
    pub fn is_usable(&self, now: Timestamp) -> bool {
        !self.must_revalidate || self.is_fresh(now)
    }

    /// Until when the copy may be used; `None` if it always may.
    #[must_use]
    pub fn usable_until(&self) -> Option<Timestamp> {
        if self.must_revalidate { self.expires } else { None }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(secs: i64) -> Timestamp {
        Timestamp::from_secs(1000 + secs)
    }

    #[test]
    fn a_stale_copy_is_usable_unless_it_must_revalidate() {
        let now = at(0);
        let stale = Caching { expires: Some(at(-10)), must_revalidate: false };
        let must_revalidate = Caching { must_revalidate: true, ..stale };
        assert!(Caching::default().is_fresh(now) && Caching::default().is_usable(now));
        assert!(!stale.is_fresh(now) && stale.is_usable(now));
        assert!(!must_revalidate.is_usable(now));
        assert!(Caching { expires: Some(at(10)), ..must_revalidate }.is_usable(now));
        assert_eq!(stale.usable_until(), None);
        assert_eq!(must_revalidate.usable_until(), Some(at(-10)));
    }
}
