//! HTTP transport abstraction, request header construction, response building,
//! and the shared demand-grown blocking worker pool for non-Apple native
//! transports.
//!
//! Each platform uses its native HTTP stack where available: `NSURLSession` on
//! Apple platforms, `HttpEngine` (falling back to `HttpURLConnection`) on
//! Android, `ureq` elsewhere, and the browser's `fetch` on Wasm
//! (`fetch_transport`).
//!
//! Request headers: `Range` for byte ranges (paired with
//! `Accept-Encoding: identity`, since a range of a compressed body isn't a
//! range of the resource; a 200 response that ignores `Range` is rejected
//! before its body is read), `If-None-Match` from the prior `ETag` else
//! `If-Modified-Since` from the prior modification date, `Accept` for tile and
//! image resources (`accept_header`), default `User-Agent`, and host-supplied
//! headers from the resource transform (which a cross-origin redirect drops; a
//! host's `Accept` or `User-Agent` replaces the default).
//!
//! Response headers are matched ASCII-case-insensitively: `Last-Modified`,
//! `ETag`, `Retry-After`, `X-Rate-Limit-Reset`, `Content-Type`, and the caching
//! headers (`Cache-Control`, `Expires`, `Date`, `Age`), which determine
//! freshness together regardless of header order.

#[cfg(not(any(target_family = "wasm", target_vendor = "apple")))]
use std::collections::VecDeque;
use std::sync::Arc;
#[cfg(not(any(target_family = "wasm", target_vendor = "apple")))]
use std::sync::mpsc;
#[cfg(not(any(target_family = "wasm", target_vendor = "apple")))]
use std::thread::JoinHandle;
#[cfg(not(any(target_family = "wasm", target_vendor = "apple")))]
use std::time::Duration;

#[cfg(not(any(target_family = "wasm", target_vendor = "apple")))]
use parking_lot::{Condvar, Mutex};

use crate::log_target;
#[cfg(not(target_family = "wasm"))]
use crate::storage::chrono::rfc1123;
use crate::storage::chrono::{Timestamp, now, parse_http_date};
use crate::storage::http_header::{CacheControl, CachingHeaders, parse_retry_headers};
use crate::storage::request::Responder;
use crate::storage::resource::{Kind, Resource, TileFormat};
use crate::storage::resource_transform::HttpHeaders;
use crate::storage::response::{Caching, Reason, ResourceError, Response, ResponseBody};

/// The default `User-Agent` of network requests outside the browser.
#[cfg(not(target_family = "wasm"))]
pub(crate) const USER_AGENT: &str = concat!("mln-rs/", env!("CARGO_PKG_VERSION"));

/// Checks that `value` is a non-empty HTTP `User-Agent` header value made of
/// printable ASCII or horizontal tabs (RFC 9110 §5.5, and accepted without
/// error by every platform transport).
pub(crate) fn validate_user_agent(value: &str) -> Result<(), mln_style::error::Error> {
    if value.trim().is_empty() {
        return Err(mln_style::error::Error::invalid_argument("HTTP User-Agent must not be empty"));
    }
    if !value.bytes().all(|byte| byte == b'\t' || (0x20..=0x7E).contains(&byte)) {
        return Err(mln_style::error::Error::invalid_argument(
            "HTTP User-Agent must contain only printable ASCII characters",
        ));
    }
    Ok(())
}

/// The default `User-Agent` header for a request that sends the host's
/// `headers`, or `None` when the host's headers set their own `User-Agent`.
#[cfg(not(target_family = "wasm"))]
#[must_use]
pub(crate) fn user_agent_header<'a>(default: &'a str, headers: &[(String, String)]) -> Option<&'a str> {
    (!headers.iter().any(|(name, _)| name.eq_ignore_ascii_case("user-agent"))).then_some(default)
}

/// The URL without its query string, for logging without leaking tokens.
#[must_use]
pub(crate) fn sanitize_url(url: &str) -> &str {
    url.split_once('?').map_or(url, |(prefix, _)| prefix)
}

/// The value of `line` if its header name matches `header`
/// ASCII-case-insensitively.
fn header_value<'a>(name: &str, header: &str, line: &'a str) -> Option<&'a str> {
    name.eq_ignore_ascii_case(header).then_some(line)
}

/// What a transport hands back: the status code, the response headers in
/// order, and the body, which only a 200 (for an unranged request) or 206
/// reads.
pub(crate) struct RawResponse {
    pub(crate) status: i64,
    pub(crate) headers: Vec<(String, String)>,
    pub(crate) body: Result<Vec<u8>, Box<ResourceError>>,
    /// Whether the response is a stored copy of unknown age, which the
    /// transport fell back on because the server couldn't be reached. It
    /// counts as expired, so the requester checks it with the server again.
    pub(crate) stale: bool,
}

/// A request handed to an HTTP transport: the resource to fetch, the host's
/// headers, and where its response goes.
pub(crate) struct TransferRequest {
    resource: Resource,
    headers: HttpHeaders,
    responder: Responder,
}

impl TransferRequest {
    #[must_use]
    pub(crate) fn new(resource: Resource, headers: HttpHeaders, responder: Responder) -> Self {
        TransferRequest { resource, headers, responder }
    }

    #[must_use]
    pub(crate) fn resource(&self) -> &Resource {
        &self.resource
    }

    /// The host's headers (`Transformed::headers`), which the transport sends
    /// besides its own, and drops when a redirect leaves the origin of the
    /// URL that sent them. A transport that can't drop them fails a
    /// redirect instead of following it.
    #[must_use]
    pub(crate) fn headers(&self) -> &[(String, String)] {
        &self.headers
    }

    /// Whether the request was dropped, so that nobody waits for the
    /// transfer any more: a transport can skip it.
    #[must_use]
    pub(crate) fn is_cancelled(&self) -> bool {
        self.responder.is_cancelled()
    }

    /// Sets what stops the transfer when the request is dropped before it
    /// finishes, such as cancelling the HTTP stack's task. It runs once, on
    /// the thread that drops the request, or right away if the request is
    /// already dropped; `finish` discards it.
    pub(crate) fn set_cancel_handler(&self, handler: impl FnOnce() + Send + 'static) {
        self.responder.on_cancel(handler);
    }

    /// Finishes the request with the transfer's result (a transfer that
    /// failed before a response, such as a connection error, is an `Err`):
    /// builds the response ([`build_response`]) and sends it to the request's
    /// callback, unless the request was dropped. Any thread may call it.
    pub(crate) fn finish(self, transfer: Result<RawResponse, Box<ResourceError>>) {
        self.responder.on_cancel(|| {});
        if !self.responder.is_cancelled() {
            self.responder.send(build_response(&self.resource, transfer));
        }
    }
}

#[cfg(test)]
#[cfg(not(target_family = "wasm"))]
impl TransferRequest {
    /// A request for `resource` whose response goes nowhere, until the
    /// returned request drops (tests).
    #[cfg(not(any(target_vendor = "apple", target_os = "android")))]
    pub(crate) fn unanswered(resource: Resource) -> (TransferRequest, crate::storage::request::Request) {
        Self::answered(resource, |_| {})
    }

    /// A request for `resource` whose response goes to `callback`, until
    /// the returned request drops (tests).
    pub(crate) fn answered(
        resource: Resource,
        callback: impl FnMut(Response) + Send + 'static,
    ) -> (TransferRequest, crate::storage::request::Request) {
        let (request, responder) = crate::storage::request::Request::new(callback);
        (TransferRequest { resource, headers: HttpHeaders::new(), responder }, request)
    }
}

/// How [`OnlineFileSource`](crate::storage::OnlineFileSource) performs its
/// transfers outside the browser, whose `fetch` it calls itself.
#[cfg(not(target_family = "wasm"))]
pub(crate) trait HttpTransport: Send + Sync {
    /// Starts the transfer of `request` without blocking the caller, and
    /// calls `request.finish` once it is done, from any thread (ureq: one
    /// of its worker threads; `NSURLSession`: its delegate queue;
    /// `HttpURLConnection`: one of the transport's worker threads). A request
    /// dropped without `finish` answers with a transport error unless it was
    /// already cancelled.
    fn start(&self, request: TransferRequest);
}

#[cfg(target_vendor = "apple")]
pub(crate) fn default_transport(user_agent: &Arc<str>) -> Arc<dyn HttpTransport> {
    Arc::new(crate::storage::nsurlsession_transport::NSURLSessionTransport::new(Arc::clone(user_agent)))
}

#[cfg(target_os = "android")]
pub(crate) fn default_transport(user_agent: &Arc<str>) -> Arc<dyn HttpTransport> {
    Arc::new(crate::storage::http_engine_transport::Transport::new(user_agent))
}

#[cfg(not(any(target_family = "wasm", target_vendor = "apple", target_os = "android")))]
pub(crate) fn default_transport(user_agent: &Arc<str>) -> Arc<dyn HttpTransport> {
    Arc::new(crate::storage::ureq_transport::Transport::new(user_agent))
}

/// Builds the outgoing HTTP request headers for `resource`, combining engine
/// defaults (`Range`, `Accept-Encoding: identity` for ranged requests,
/// conditional validators, `Accept`, and optional `default_user_agent`) with
/// host-supplied `extra_headers`.
///
/// A host-supplied `Accept` or `User-Agent` replaces the engine default.
#[cfg(not(target_family = "wasm"))]
#[must_use]
pub(crate) fn build_request_headers(
    resource: &Resource,
    extra_headers: &[(String, String)],
    default_user_agent: Option<&str>,
) -> Vec<(String, String)> {
    let mut headers = Vec::with_capacity(extra_headers.len() + 4);
    if let Some(range) = range_header(resource) {
        // A range of a compressed body isn't a range of the resource.
        headers.push(("Range".to_owned(), range));
        headers.push(("Accept-Encoding".to_owned(), "identity".to_owned()));
    }
    // If there's already a response, set the correct etags/modified headers to
    // make sure we are getting a 304 response if possible. This avoids
    // redownloading unchanged data.
    if let Some(prior) = &resource.prior {
        if let Some(etag) = &prior.etag {
            headers.push(("If-None-Match".to_owned(), etag.clone()));
        } else if let Some(modified) = prior.modified {
            headers.push(("If-Modified-Since".to_owned(), rfc1123(modified)));
        }
    }
    if let Some(accept) = accept_header(resource, extra_headers) {
        headers.push(("Accept".to_owned(), accept.to_owned()));
    }
    if let Some(user_agent) = default_user_agent.and_then(|ua| user_agent_header(ua, extra_headers)) {
        headers.push(("User-Agent".to_owned(), user_agent.to_owned()));
    }
    headers.extend(extra_headers.iter().cloned());
    headers
}

/// Parsed response headers relevant to caching, validation, retries and format
/// diagnostics.
struct ParsedHeaders<'a> {
    modified: Option<Timestamp>,
    etag: Option<String>,
    cache_control: Option<String>,
    expires: Option<&'a str>,
    date: Option<Timestamp>,
    age: Option<u64>,
    retry_after: Option<String>,
    x_rate_limit_reset: Option<String>,
    content_type: Option<&'a str>,
    total_size: Option<u64>,
}

fn parse_headers(headers: &[(String, String)]) -> ParsedHeaders<'_> {
    let mut parsed = ParsedHeaders {
        modified: None,
        etag: None,
        cache_control: None,
        expires: None,
        date: None,
        age: None,
        retry_after: None,
        x_rate_limit_reset: None,
        content_type: None,
        total_size: None,
    };
    for (name, value) in headers {
        let (name, value) = (name.as_str(), value.as_str());
        if let Some(value) = header_value(name, "last-modified", value) {
            parsed.modified = parse_http_date(value);
        } else if let Some(value) = header_value(name, "etag", value) {
            parsed.etag = Some(value.to_owned());
        } else if let Some(value) = header_value(name, "cache-control", value) {
            // A field's lines are one comma-separated list (RFC 9110 §5.3).
            match &mut parsed.cache_control {
                Some(list) => {
                    list.push(',');
                    list.push_str(value);
                }
                None => parsed.cache_control = Some(value.to_owned()),
            }
        } else if let Some(value) = header_value(name, "expires", value) {
            parsed.expires = Some(value);
        } else if let Some(value) = header_value(name, "date", value) {
            parsed.date = parse_http_date(value);
        } else if let Some(value) = header_value(name, "age", value) {
            // Delta-seconds too large to hold are as old as can be.
            let value = value.trim();
            parsed.age = (!value.is_empty() && value.bytes().all(|b| b.is_ascii_digit()))
                .then(|| value.parse::<u64>().unwrap_or(u64::MAX));
        } else if let Some(value) = header_value(name, "retry-after", value) {
            parsed.retry_after = Some(value.to_owned());
        } else if let Some(value) = header_value(name, "x-rate-limit-reset", value) {
            parsed.x_rate_limit_reset = Some(value.to_owned());
        } else if let Some(value) = header_value(name, "content-type", value) {
            parsed.content_type = Some(value);
        } else if let Some(value) = header_value(name, "content-range", value) {
            parsed.total_size = value
                .trim()
                .split_once(' ')
                .filter(|(unit, _)| unit.eq_ignore_ascii_case("bytes"))
                .and_then(|(_, range)| range.rsplit_once('/'))
                .and_then(|(_, total)| total.trim().parse().ok());
        }
    }
    parsed
}

/// Computes caching rules and `no_store` from HTTP response headers.
fn parse_caching(resource: &Resource, status: i64, stale: bool, headers: &ParsedHeaders<'_>) -> (Caching, bool) {
    let mut caching = Caching::default();
    let mut no_store = false;
    let not_modified = status == 304;
    let prior_must_revalidate = resource.prior.as_ref().is_some_and(|prior| prior.caching.must_revalidate);
    if not_modified && headers.cache_control.is_none() && headers.expires.is_none() && prior_must_revalidate {
        // A 304 carries the caching headers its 200 would (RFC 9110
        // §15.4.5), so without them the 200 had none either, and the
        // heuristic below applies. A copy that must revalidate, though, came
        // with `Cache-Control`: it stays one, stale at once.
        caching = Caching { expires: Some(now()), must_revalidate: true };
    } else if matches!(status, 200 | 204 | 206 | 304) || (status == 404 && resource.kind == Kind::Tile) {
        let cache_control = headers.cache_control.as_deref().map(CacheControl::parse).unwrap_or_default();
        // A 304's heuristic counts from when the copy it renews changed.
        let prior_modified = resource.prior.as_ref().and_then(|prior| prior.modified);
        let last_modified = if not_modified { headers.modified.or(prior_modified) } else { headers.modified };
        let caching_headers = CachingHeaders {
            cache_control: &cache_control,
            expires: headers.expires,
            date: headers.date,
            age: headers.age,
            last_modified,
        };
        let freshness = caching_headers.freshness(now());
        caching = Caching { expires: Some(freshness.expires), must_revalidate: freshness.must_revalidate };
        no_store = freshness.no_store;
    }
    if stale {
        let now = now();
        caching.expires = Some(caching.expires.map_or(now, |expires| expires.min(now)));
    }
    (caching, no_store)
}

/// The response to `resource` from a finished transfer: its status, headers
/// and body, or the transfer's error.
pub(crate) fn build_response(resource: &Resource, transfer: Result<RawResponse, Box<ResourceError>>) -> Response {
    let transfer = match transfer {
        Ok(transfer) => transfer,
        Err(error) => return Response { body: ResponseBody::Error(error), ..Response::no_content() },
    };
    if range_ignored(resource, transfer.status) {
        return Response::error(range_not_supported_error());
    }

    let parsed = parse_headers(&transfer.headers);
    if matches!(transfer.status, 200 | 206)
        && let Some(content_type) = parsed.content_type
    {
        warn_of_other_vector_format(resource, content_type);
    }

    let response_code = transfer.status;
    let body = if response_code == 200 || response_code == 206 {
        match transfer.body {
            Ok(data) => ResponseBody::Data(Arc::new(data)),
            // A body that failed to arrive after a success status is the
            // transfer's error, not a status.
            Err(error) => ResponseBody::Error(error),
        }
    } else if response_code == 204 {
        ResponseBody::NoContent
    } else if response_code == 404 && resource.kind == Kind::Tile {
        ResponseBody::AbsentTile
    } else if response_code == 304 {
        ResponseBody::NotModified
    } else if response_code == 404 {
        ResponseBody::Error(Box::new(ResourceError::new(Reason::NotFound, "HTTP status code 404")))
    } else if response_code == 429 {
        ResponseBody::Error(Box::new(ResourceError::with_retry_after(
            Reason::RateLimit,
            "HTTP status code 429",
            parse_retry_headers(parsed.retry_after.as_deref(), parsed.x_rate_limit_reset.as_deref()),
        )))
    } else if response_code == 408 {
        // The server timed out waiting for the request, which may be sent again.
        ResponseBody::Error(Box::new(ResourceError::new(Reason::Connection, "HTTP status code 408")))
    } else if (500..600).contains(&response_code) {
        // A 503's `Retry-After` says how long the server expects to be unavailable.
        ResponseBody::Error(Box::new(ResourceError::with_retry_after(
            Reason::Server,
            format!("HTTP status code {response_code}"),
            parse_retry_headers(parsed.retry_after.as_deref(), None),
        )))
    } else {
        ResponseBody::Error(Box::new(ResourceError::new(Reason::Other, format!("HTTP status code {response_code}"))))
    };

    // A response the cache may keep, and a 304 that renews the cached copy,
    // carry caching rules; an error doesn't.
    let (caching, no_store) = if matches!(body, ResponseBody::Error(_)) {
        (Caching::default(), false)
    } else {
        parse_caching(resource, response_code, transfer.stale, &parsed)
    };

    Response { total_size: parsed.total_size, body, modified: parsed.modified, etag: parsed.etag, caching, no_store }
}

/// Whether a response with `status` to `resource` ignored its `Range`
/// header (a 200 to a ranged request), so the transport must stop before
/// reading the body.
#[must_use]
pub(crate) fn range_ignored(resource: &Resource, status: i64) -> bool {
    resource.data_range.is_some() && status == 200
}

/// The error for a server that answered 200 to a ranged request, ignoring
/// its `Range` header. Transports return this before reading the body so a
/// large archive isn't downloaded to discover the server doesn't support
/// range requests; [`build_response`] rejects the same case for any
/// transport that hands a 200 through.
#[must_use]
pub(crate) fn range_not_supported_error() -> ResourceError {
    ResourceError::new(
        Reason::Other,
        "HTTP server responded with 200 OK to a ranged request; HTTP Range requests must be supported",
    )
}

/// The `Range` request header for a resource's data range, for transports
/// (`TransferRequest::resource`).
#[must_use]
pub(crate) fn range_header(resource: &Resource) -> Option<String> {
    resource.data_range.map(|(first, second)| format!("bytes={first}-{second}"))
}

/// The `Accept` request header of a request for `resource` that sends the
/// host's `headers`: the media types of what the resource decodes as, then,
/// less wanted, any other, so that a server that offers none of them doesn't
/// refuse the request. `None` for a resource that decodes whatever comes, or
/// when the host's headers set their own `Accept`. Each value is one that a
/// browser's fetch sends without a CORS preflight.
#[must_use]
pub(crate) fn accept_header(resource: &Resource, headers: &[(String, String)]) -> Option<&'static str> {
    if headers.iter().any(|(name, _)| name.eq_ignore_ascii_case("accept")) {
        return None;
    }
    let format = match resource.kind {
        Kind::Tile => resource.tile_data.as_ref()?.format,
        Kind::Image | Kind::SpriteImage => TileFormat::Image,
        Kind::Unknown | Kind::Style | Kind::Source | Kind::Glyphs | Kind::SpriteJSON | Kind::Plugin => return None,
    };
    Some(match format {
        TileFormat::Mvt => "application/vnd.mapbox-vector-tile, application/x-protobuf, */*;q=0.1",
        TileFormat::Mlt => "application/vnd.maplibre-tile, */*;q=0.1",
        TileFormat::Image => "image/png, image/webp, image/jpeg, */*;q=0.1",
    })
}

/// The vector tile format that a `Content-Type` value names, if it names one.
fn vector_tile_format(content_type: &str) -> Option<TileFormat> {
    let essence = content_type.split(';').next().unwrap_or_default().trim();
    let is = |media_type: &str| essence.eq_ignore_ascii_case(media_type);
    if is("application/vnd.maplibre-tile") || is("application/vnd.maplibre-vector-tile") {
        Some(TileFormat::Mlt)
    } else if is("application/vnd.mapbox-vector-tile") || is("application/x-protobuf") {
        Some(TileFormat::Mvt)
    } else {
        None
    }
}

/// Warns when `resource` is a vector tile and its response's `content_type`
/// names the other vector format: the source's `encoding` is likely wrong,
/// or the server ignored the `Accept` header. The tile still decodes as its
/// tileset's format.
fn warn_of_other_vector_format(resource: &Resource, content_type: &str) {
    let Some(expected) = resource.tile_data.as_ref().map(|tile| tile.format) else {
        return;
    };
    let name = match expected {
        TileFormat::Mvt => "MVT",
        TileFormat::Mlt => "MLT",
        TileFormat::Image => return,
    };
    if vector_tile_format(content_type).is_some_and(|sent| sent != expected) {
        tracing::warn!(
            target: log_target::HTTP_REQUEST,
            url = %resource.url,
            expected = name,
            actual = content_type,
            "The response's content type isn't the tileset's tile format"
        );
    }
}

/// Whether two absolute `http` or `https` URLs have the same origin: scheme,
/// host and port, the scheme's default port when there's none, ignoring
/// letter case. False when either isn't such a URL.
#[cfg(not(target_family = "wasm"))]
pub(crate) fn same_origin(left: &str, right: &str) -> bool {
    matches!((origin(left), origin(right)), (Some(left), Some(right)) if left == right)
}

/// The lowercased scheme and host, and the port, of an `http` or `https` URL.
#[cfg(not(target_family = "wasm"))]
fn origin(url: &str) -> Option<(String, String, u16)> {
    let (scheme, rest) = url.split_once("://")?;
    let scheme_lower = scheme.to_ascii_lowercase();
    let default_port = match scheme_lower.as_str() {
        "http" => 80,
        "https" => 443,
        _ => return None,
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or(rest);
    let host_and_port = authority.rsplit_once('@').map_or(authority, |(_, host_and_port)| host_and_port);
    let (host, port) = match host_and_port.strip_prefix('[') {
        // An IPv6 address.
        Some(bracketed) => {
            let (host, after) = bracketed.split_once(']')?;
            (host, after.strip_prefix(':'))
        }
        None => match host_and_port.rsplit_once(':') {
            Some((host, port)) => (host, Some(port)),
            None => (host_and_port, None),
        },
    };
    let port = match port {
        None | Some("") => default_port,
        Some(port) => port.parse().ok()?,
    };
    (!host.is_empty()).then(|| (scheme_lower, host.to_ascii_lowercase(), port))
}

/// How long shutting down a [`BlockingHttpPool`] waits for its workers.
/// Interrupting active transfers ends reads, writes and TLS handshakes at once,
/// so only an uninterruptible name lookup or TCP connect lasts longer: a second
/// covers a lookup or connect that is merely slow without holding up runtime
/// teardown for an OS connect timeout.
#[cfg(not(any(target_family = "wasm", target_vendor = "apple")))]
const STOP_TIMEOUT: Duration = Duration::from_secs(1);

#[cfg(not(any(target_family = "wasm", target_vendor = "apple")))]
struct PoolState {
    inner: Mutex<PoolInner>,
    wake: Condvar,
}

#[cfg(not(any(target_family = "wasm", target_vendor = "apple")))]
struct PoolInner {
    queue: VecDeque<TransferRequest>,
    workers: usize,
    idle: usize,
    handles: Vec<JoinHandle<()>>,
    closed: bool,
    /// Cloned into each spawned worker; cleared on shutdown so `ended`
    /// disconnects once the last worker exits.
    running: Option<mpsc::Sender<()>>,
}

/// Demand-grown worker pool for blocking HTTP transports (`ureq` and Android
/// `HttpURLConnection`). Spawns worker threads lazily only when queued work
/// exceeds idle workers, up to `max_workers`.
#[cfg(not(any(target_family = "wasm", target_vendor = "apple")))]
pub(crate) struct BlockingHttpPool {
    state: Arc<PoolState>,
    /// Disconnects once every spawned worker has returned.
    ended: Mutex<Option<mpsc::Receiver<()>>>,
    handler: Arc<dyn Fn(TransferRequest) + Send + Sync>,
    max_workers: usize,
}

#[cfg(not(any(target_family = "wasm", target_vendor = "apple")))]
impl BlockingHttpPool {
    pub(crate) fn new(max_workers: usize, handler: impl Fn(TransferRequest) + Send + Sync + 'static) -> Self {
        let (running, ended) = mpsc::channel();
        let state = Arc::new(PoolState {
            inner: Mutex::new(PoolInner {
                queue: VecDeque::new(),
                workers: 0,
                idle: 0,
                handles: Vec::new(),
                closed: false,
                running: Some(running),
            }),
            wake: Condvar::new(),
        });
        BlockingHttpPool {
            state,
            ended: Mutex::new(Some(ended)),
            handler: Arc::new(handler),
            max_workers: max_workers.max(1),
        }
    }

    pub(crate) fn start(&self, request: TransferRequest) {
        if request.is_cancelled() {
            return;
        }
        let spawn_args = {
            let mut inner = self.state.inner.lock();
            if inner.closed {
                return;
            }
            inner.queue.push_back(request);
            let args = if inner.idle < inner.queue.len()
                && inner.workers < self.max_workers
                && let Some(running) = inner.running.clone()
            {
                let index = inner.workers;
                inner.workers += 1;
                Some((index, running))
            } else {
                None
            };
            self.state.wake.notify_one();
            args
        };
        let Some((index, running)) = spawn_args else {
            return;
        };
        let state = Arc::clone(&self.state);
        let handler = Arc::clone(&self.handler);
        let mut failed: Vec<TransferRequest> = Vec::new();
        let mut fail_message: Option<String> = None;
        match crate::exec::thread::spawn(format!("HTTPTransport {index}"), move || {
            let _running = running;
            pool_worker(&state, &*handler);
        }) {
            Ok(handle) => {
                let mut inner = self.state.inner.lock();
                inner.handles.push(handle);
            }
            Err(error) => {
                tracing::error!(
                    target: log_target::HTTP_REQUEST,
                    error = %error,
                    "HTTP transport worker thread failed to start"
                );
                let mut inner = self.state.inner.lock();
                inner.workers = inner.workers.saturating_sub(1);
                if inner.workers == 0 {
                    // Drain every queued transfer outside the mutex so none
                    // are left stranded when no workers remain to run them.
                    failed.extend(inner.queue.drain(..));
                    fail_message = Some(error.to_string());
                }
            }
        }
        if let Some(message) = fail_message {
            for request in failed {
                request.finish(Err(Box::new(ResourceError::new(
                    Reason::Other,
                    format!("HTTP transport worker failed to start: {message}"),
                ))));
            }
        }
    }

    /// Stops the pool, runs `interrupt` to unblock active transfers, and waits
    /// up to `STOP_TIMEOUT` for spawned workers to finish.
    pub(crate) fn shut_down(&mut self, interrupt: impl FnOnce()) {
        let Some(ended) = self.ended.get_mut().take() else { return };
        let (handles, pending) = {
            let mut inner = self.state.inner.lock();
            inner.closed = true;
            let pending = std::mem::take(&mut inner.queue);
            inner.running = None;
            (std::mem::take(&mut inner.handles), pending)
        };
        // Drop queued transfers outside the pool mutex so their Drop error
        // callbacks cannot deadlock by re-entering the transport.
        drop(pending);
        self.state.wake.notify_all();
        interrupt();
        if matches!(ended.recv_timeout(STOP_TIMEOUT), Err(mpsc::RecvTimeoutError::Disconnected)) {
            for handle in handles {
                let _ = handle.join();
            }
        }
    }

    #[cfg(test)]
    fn worker_count(&self) -> usize {
        self.state.inner.lock().workers
    }
}

#[cfg(not(any(target_family = "wasm", target_vendor = "apple")))]
impl Drop for BlockingHttpPool {
    fn drop(&mut self) {
        self.shut_down(|| {});
    }
}

#[cfg(not(any(target_family = "wasm", target_vendor = "apple")))]
fn pool_worker(state: &PoolState, handler: &(dyn Fn(TransferRequest) + Send + Sync)) {
    struct WorkerGuard<'a>(&'a PoolState);
    impl Drop for WorkerGuard<'_> {
        fn drop(&mut self) {
            let mut inner = self.0.inner.lock();
            inner.workers = inner.workers.saturating_sub(1);
        }
    }
    let _guard = WorkerGuard(state);
    loop {
        let request = {
            let mut inner = state.inner.lock();
            loop {
                if inner.closed {
                    return;
                }
                if let Some(request) = inner.queue.pop_front() {
                    break request;
                }
                inner.idle += 1;
                state.wake.wait(&mut inner);
                inner.idle -= 1;
            }
        };
        if request.is_cancelled() {
            continue;
        }
        handler(request);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::resource::Prior;

    fn response(status: i64, headers: &[(&str, &str)], resource: &Resource) -> Response {
        let transfer = RawResponse {
            status,
            headers: headers.iter().map(|(name, value)| ((*name).to_owned(), (*value).to_owned())).collect(),
            body: Ok(b"tile".to_vec()),
            stale: false,
        };
        build_response(resource, Ok(transfer))
    }

    #[test]
    fn a_byte_range_can_report_the_whole_resources_size() {
        let mut resource = Resource::source("https://example.com/video");
        resource.data_range = Some((0, 3));
        let size = |range| response(206, &[("Content-Range", range)], &resource).total_size;
        assert_eq!(size("Bytes 0-3/1234"), Some(1234));
        assert_eq!(size("bytes 0-3/*"), None);
        assert_eq!(size("items 0-3/1234"), None);
        assert_eq!(size("bytes 0-3"), None);
    }

    #[test]
    fn a_stored_copy_of_unknown_age_counts_as_expired() {
        let resource = Resource::new(Kind::Tile, "http://example.com/tile.pbf".to_owned());
        let headers = &[("Cache-Control", "max-age=43200")];
        let before = now();
        let fresh = response(200, headers, &resource);
        assert!(fresh.caching.expires.is_some_and(|expires| expires > before));
        let transfer = RawResponse {
            status: 200,
            headers: vec![("Cache-Control".to_owned(), "max-age=43200".to_owned())],
            body: Ok(b"tile".to_vec()),
            stale: true,
        };
        let stale = build_response(&resource, Ok(transfer));
        assert!(stale.caching.expires.is_some_and(|expires| expires <= now()));
        assert!(!stale.caching.must_revalidate);
        assert!(stale.data().is_some() && !stale.is_error());
    }

    /// A 200 to a ranged request is rejected as an error without caching rules;
    /// a 206 delivers the range as usual.
    #[test]
    fn a_200_to_a_ranged_request_is_an_error_without_caching_rules() {
        let mut resource = Resource::new(Kind::Source, "https://example.com/archive.pmtiles");
        resource.data_range = Some((1, 2));
        let ignored = response(200, &[("Cache-Control", "max-age=600")], &resource);
        let error = ignored.error_ref().expect("error");
        assert_eq!(Reason::Other, error.reason);
        assert!(error.message.contains("Range"), "{}", error.message);
        assert!(ignored.data().is_none());
        assert_eq!(None, ignored.caching.expires);

        let partial = response(206, &[("Cache-Control", "max-age=600")], &resource);
        assert_eq!(None, partial.error_ref());
        assert_eq!(Some(b"tile".as_slice()), partial.data().map(|d| d.as_slice()));
        assert!(partial.caching.expires.is_some());
    }

    fn tile() -> Resource {
        Resource::new(Kind::Tile, "https://example.com/0/0/0.png")
    }

    fn tile_of(format: TileFormat) -> Resource {
        let scheme = mln_style::tileset::Scheme::Xyz;
        Resource::tile(
            "https://example.com/{z}/{x}/{y}",
            1.0,
            0,
            0,
            0,
            scheme,
            format,
            crate::storage::LoadingMethod::All,
        )
    }

    #[test]
    fn tiles_and_images_accept_what_they_decode_as_first() {
        let accept = |resource: &Resource| accept_header(resource, &[]);
        assert_eq!(
            Some("application/vnd.mapbox-vector-tile, application/x-protobuf, */*;q=0.1"),
            accept(&tile_of(TileFormat::Mvt))
        );
        assert_eq!(Some("application/vnd.maplibre-tile, */*;q=0.1"), accept(&tile_of(TileFormat::Mlt)));
        let images = Some("image/png, image/webp, image/jpeg, */*;q=0.1");
        assert_eq!(images, accept(&tile_of(TileFormat::Image)));
        assert_eq!(images, accept(&Resource::image("https://example.com/image")));
        assert_eq!(images, accept(&Resource::sprite_image("https://example.com/sprite", 1.0)));
        assert_eq!(None, accept(&Resource::style("https://example.com/style.json")));
        assert_eq!(None, accept(&Resource::sprite_json("https://example.com/sprite", 1.0)));
    }

    #[test]
    fn a_hosts_accept_replaces_the_defaults() {
        let headers = [("accept".to_owned(), "application/x-custom".to_owned())];
        assert_eq!(None, accept_header(&tile_of(TileFormat::Mlt), &headers));
        let other = [("X-Token".to_owned(), "a".to_owned())];
        assert_eq!(Some("application/vnd.maplibre-tile, */*;q=0.1"), accept_header(&tile_of(TileFormat::Mlt), &other));
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn a_hosts_user_agent_replaces_the_default() {
        let headers = [("user-agent".to_owned(), "Custom/1.0".to_owned())];
        assert_eq!(None, user_agent_header("App/1.0", &headers));
        let other = [("X-Token".to_owned(), "a".to_owned())];
        assert_eq!(Some("App/1.0"), user_agent_header("App/1.0", &other));
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn request_headers_combine_engine_defaults_and_host_overrides() {
        let mut resource = tile_of(TileFormat::Mlt);
        resource.data_range = Some((10, 20));
        resource.prior = Some(Prior {
            etag: Some("\"v1\"".to_owned()),
            modified: Some(Timestamp::from_secs(1_420_070_400)),
            ..Prior::default()
        });
        let extra = [("X-Token".to_owned(), "secret".to_owned()), ("User-Agent".to_owned(), "Override/2.0".to_owned())];
        let built = build_request_headers(&resource, &extra, Some("Default/1.0"));
        assert_eq!(
            built,
            vec![
                ("Range".to_owned(), "bytes=10-20".to_owned()),
                ("Accept-Encoding".to_owned(), "identity".to_owned()),
                ("If-None-Match".to_owned(), "\"v1\"".to_owned()),
                ("Accept".to_owned(), "application/vnd.maplibre-tile, */*;q=0.1".to_owned()),
                ("X-Token".to_owned(), "secret".to_owned()),
                ("User-Agent".to_owned(), "Override/2.0".to_owned()),
            ]
        );
        // Without host headers (e.g. after a cross-origin redirect), engine
        // defaults return and no host headers remain.
        let stripped = build_request_headers(&resource, &[], Some("Default/1.0"));
        assert_eq!(
            stripped,
            vec![
                ("Range".to_owned(), "bytes=10-20".to_owned()),
                ("Accept-Encoding".to_owned(), "identity".to_owned()),
                ("If-None-Match".to_owned(), "\"v1\"".to_owned()),
                ("Accept".to_owned(), "application/vnd.maplibre-tile, */*;q=0.1".to_owned()),
                ("User-Agent".to_owned(), "Default/1.0".to_owned()),
            ]
        );
    }

    #[test]
    fn user_agent_validation_accepts_printable_ascii_only() {
        for valid in ["MyApp/1.0", "io.openbeta", "MyApp/1.0 (Android 15)\tmln-rs"] {
            assert!(validate_user_agent(valid).is_ok(), "{valid:?}");
        }
        for invalid in ["", "   \t ", "bad\r\nvalue", "bad\0value", "bad\x7fvalue", "café/1.0"] {
            assert!(validate_user_agent(invalid).is_err(), "{invalid:?}");
        }
    }

    /// A browser preflights a cross-origin request whose `Accept` isn't
    /// CORS-safelisted (Fetch standard, "CORS-safelisted request-header").
    #[test]
    fn every_accept_is_cors_safelisted() {
        let resources = [
            tile_of(TileFormat::Mvt),
            tile_of(TileFormat::Mlt),
            tile_of(TileFormat::Image),
            Resource::image("https://example.com/image"),
        ];
        for resource in &resources {
            let accept = accept_header(resource, &[]).unwrap();
            let unsafe_byte = |b: u8| (b < 0x20 && b != b'\t') || b == 0x7f || b"\"():<>?@[\\]{}".contains(&b);
            assert!(accept.len() <= 128 && !accept.bytes().any(unsafe_byte), "{accept}");
        }
    }

    #[test]
    fn content_types_name_vector_tile_formats() {
        assert_eq!(Some(TileFormat::Mlt), vector_tile_format("application/vnd.maplibre-tile"));
        assert_eq!(Some(TileFormat::Mlt), vector_tile_format("application/vnd.maplibre-vector-tile"));
        assert_eq!(Some(TileFormat::Mvt), vector_tile_format("Application/X-Protobuf; charset=binary"));
        assert_eq!(Some(TileFormat::Mvt), vector_tile_format("application/vnd.mapbox-vector-tile"));
        assert_eq!(None, vector_tile_format("application/octet-stream"));
    }

    #[test]
    fn a_vector_tile_of_the_other_format_warns_and_still_delivers() {
        let log = crate::tests::log_capture::LogCapture::new();
        let res = response(200, &[("Content-Type", "application/x-protobuf")], &tile_of(TileFormat::Mlt));
        assert!(res.data().is_some() && !res.is_error());
        let warning = "The response's content type isn't the tileset's tile format \
                       url=https://example.com/0/0/0 expected=MLT actual=application/x-protobuf";
        assert_eq!(1, log.count(tracing::Level::WARN, log_target::HTTP_REQUEST, warning));
        assert_eq!(0, log.unchecked_count());
    }

    #[test]
    fn a_vector_tile_of_its_own_or_no_named_format_doesnt_warn() {
        let log = crate::tests::log_capture::LogCapture::new();
        response(200, &[("Content-Type", "application/vnd.maplibre-tile")], &tile_of(TileFormat::Mlt));
        response(200, &[("Content-Type", "application/octet-stream")], &tile_of(TileFormat::Mlt));
        response(200, &[("Content-Type", "application/x-protobuf")], &tile_of(TileFormat::Mvt));
        response(200, &[("Content-Type", "application/x-protobuf")], &tile_of(TileFormat::Image));
        response(404, &[("Content-Type", "application/x-protobuf")], &tile_of(TileFormat::Mlt));
        assert_eq!(0, log.unchecked_count());
    }

    /// Seconds from now until the response expires.
    fn lifetime(res: &Response) -> i64 {
        res.caching.expires.expect("expires").secs_since_epoch() - now().secs_since_epoch()
    }

    /// A response's caching rules come from its headers, as servers send
    /// them, in any order and over several lines, and a 304 renews the
    /// requester's copy: with a heuristic lifetime from its modification
    /// date, unless it must revalidate. `None` is a response stale at once.
    #[test]
    fn caching_rules_come_from_the_headers() {
        type Case = (i64, &'static [(&'static str, &'static str)], Option<Timestamp>, bool, Option<i64>, bool);
        let modified = Some(Timestamp::from_secs(now().secs_since_epoch() - 1000));
        #[rustfmt::skip]
        let cases: [Case; 8] = [
            // NSURLSession's order on Apple platforms, and the other.
            (200, &[("Cache-Control", "max-age=600"), ("Expires", "Fri, 20 Nov 2026 22:59:19 GMT"), ("Age", "530")], None, false, Some(70), false),
            (200, &[("Expires", "Fri, 20 Nov 2026 22:59:19 GMT"), ("Cache-Control", "max-age=600"), ("Age", "530")], None, false, Some(70), false),
            (200, &[("Expires", "Sat, 21 Nov 2026 00:21:36 GMT"), ("Cache-Control", "max-age=3600"), ("cache-control", "public"), ("Age", "1134")], None, false, Some(3600 - 1134), false),
            (200, &[("Cache-Control", "max-age=600"), ("Age", "99999999999999999999999")], None, false, None, false),
            (304, &[("Cache-Control", "public")], modified, false, Some(100), false),
            (304, &[("ETag", "\"a\"")], modified, false, Some(100), false),
            (304, &[("ETag", "\"a\"")], modified, true, None, true),
            // A 200 without `Last-Modified` gets no heuristic from the copy's.
            (200, &[("Cache-Control", "public")], modified, false, None, false),
        ];
        for (status, headers, prior_modified, prior_must_revalidate, expected, must_revalidate) in cases {
            let mut resource = tile();
            if prior_modified.is_some() || prior_must_revalidate {
                resource.prior = Some(Prior {
                    modified: prior_modified,
                    caching: Caching { expires: None, must_revalidate: prior_must_revalidate },
                    ..Prior::default()
                });
            }
            let res = response(status, headers, &resource);
            assert_eq!(status == 304, res.is_not_modified(), "{headers:?}");
            assert_eq!(must_revalidate, res.caching.must_revalidate, "{headers:?}");
            match expected {
                Some(expected) => assert!((lifetime(&res) - expected).abs() <= 1, "{headers:?}: {}s", lifetime(&res)),
                None => assert!(lifetime(&res) <= 0, "{headers:?}: {}s", lifetime(&res)),
            }
        }
    }

    #[test]
    fn no_store_is_not_stored() {
        assert!(response(200, &[("Cache-Control", "no-store")], &tile()).no_store);
    }

    #[test]
    fn an_error_has_no_caching_rules() {
        let res = response(503, &[("Cache-Control", "max-age=600")], &tile());
        assert!(res.is_error());
        assert_eq!(None, res.caching.expires);
    }

    #[cfg(not(any(target_family = "wasm", target_vendor = "apple")))]
    #[test]
    fn blocking_pool_spawns_workers_lazily_up_to_cap() {
        let (entered_tx, entered_rx) = mpsc::channel();
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let release_worker = Arc::clone(&release);
        let pool = BlockingHttpPool::new(3, move |request| {
            let _ = entered_tx.send(());
            let mut ready = release_worker.0.lock();
            while !*ready {
                release_worker.1.wait(&mut ready);
            }
            drop(ready);
            request.finish(Ok(RawResponse { status: 204, headers: Vec::new(), body: Ok(Vec::new()), stale: false }));
        });
        assert_eq!(0, pool.worker_count());

        // Start 4 concurrent requests against a cap of 3: exactly 3 workers spawn.
        let (done_tx, done_rx) = mpsc::channel();
        let _requests: Vec<_> = (0..4)
            .map(|i| {
                let done_tx = done_tx.clone();
                let (transfer, request) =
                    TransferRequest::answered(Resource::style(&format!("http://example.invalid/{i}")), move |_| {
                        let _ = done_tx.send(());
                    });
                pool.start(transfer);
                request
            })
            .collect();
        for _ in 0..3 {
            entered_rx.recv().unwrap();
        }
        assert_eq!(3, pool.worker_count());

        // Unblock workers so all 4 requests complete without spawning a 4th thread.
        *release.0.lock() = true;
        release.1.notify_all();
        for _ in 0..4 {
            done_rx.recv().unwrap();
        }
        assert_eq!(3, pool.worker_count());
    }
}
