//! `runtime.h`'s resource providers: the host's callback that serves a
//! runtime's network requests, the routes that say which requests it serves,
//! and the request handles it answers through.
//!
//! A request's handle lives until an answer or a release ends it. Answering
//! a request ends its handle whether the answer is taken or refused, and a
//! request that ends without an answer fails.

use core::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use ::mln_runtime::{ResourceProvider, ResourceRequest};
use mln_engine::storage::chrono::Timestamp;
use mln_engine::storage::resource::{Kind, Priority, Usage};
use mln_engine::storage::response::{Caching, Reason};
use mln_engine::storage::{LoadingMethod, Resource, ResourceError, Response, ResponseBody, StoragePolicy};

use crate::buffer::{self, LentText};
use crate::callback::Registration;
use crate::completion::PendingCompletion;
use crate::error::Error;
use crate::generated::abi::{KNOWN_RESOURCE_KIND_FLAGS, KNOWN_RESOURCE_RESPONSE_FIELDS};
use crate::generated::types::{
    MLN_RESOURCE_ERROR_REASON_CONNECTION, MLN_RESOURCE_ERROR_REASON_NOT_FOUND, MLN_RESOURCE_ERROR_REASON_RATE_LIMIT,
    MLN_RESOURCE_ERROR_REASON_SERVER, MLN_RESOURCE_KIND_FLAG_ALL, MLN_RESOURCE_KIND_GLYPHS, MLN_RESOURCE_KIND_IMAGE,
    MLN_RESOURCE_KIND_PLUGIN, MLN_RESOURCE_KIND_SOURCE, MLN_RESOURCE_KIND_SPRITE_IMAGE, MLN_RESOURCE_KIND_SPRITE_JSON,
    MLN_RESOURCE_KIND_STYLE, MLN_RESOURCE_KIND_TILE, MLN_RESOURCE_KIND_UNKNOWN, MLN_RESOURCE_LOADING_METHOD_ALL,
    MLN_RESOURCE_LOADING_METHOD_CACHE_ONLY, MLN_RESOURCE_LOADING_METHOD_NETWORK_ONLY, MLN_RESOURCE_PRIORITY_LOW,
    MLN_RESOURCE_PRIORITY_REGULAR, MLN_RESOURCE_REQUEST_PRIOR_EXPIRES, MLN_RESOURCE_REQUEST_PRIOR_MODIFIED,
    MLN_RESOURCE_REQUEST_RANGE, MLN_RESOURCE_RESPONSE_EXPIRES, MLN_RESOURCE_RESPONSE_MODIFIED,
    MLN_RESOURCE_RESPONSE_RETRY_AFTER, MLN_RESOURCE_RESPONSE_STATUS_ERROR, MLN_RESOURCE_RESPONSE_STATUS_NO_CONTENT,
    MLN_RESOURCE_RESPONSE_STATUS_NOT_MODIFIED, MLN_RESOURCE_RESPONSE_STATUS_OK,
    MLN_RESOURCE_RESPONSE_STATUS_PASS_THROUGH, MLN_RESOURCE_STORAGE_POLICY_PERMANENT,
    MLN_RESOURCE_STORAGE_POLICY_VOLATILE, MLN_RESOURCE_USAGE_OFFLINE, MLN_RESOURCE_USAGE_ONLINE, MLN_STATUS_OK,
    mln_completion, mln_diagnostic, mln_resource_error_reason, mln_resource_kind, mln_resource_provider,
    mln_resource_range, mln_resource_request, mln_resource_request_cancel_handler, mln_resource_request_info,
    mln_resource_response, mln_resource_route, mln_runtime, mln_status,
};
use crate::handles::{HandleKind, HandleTable};
use crate::{abi, runtime};

/// The header's value for a resource kind.
pub(crate) fn abi_kind(kind: Kind) -> mln_resource_kind {
    match kind {
        Kind::Unknown => MLN_RESOURCE_KIND_UNKNOWN,
        Kind::Style => MLN_RESOURCE_KIND_STYLE,
        Kind::Source => MLN_RESOURCE_KIND_SOURCE,
        Kind::Tile => MLN_RESOURCE_KIND_TILE,
        Kind::Glyphs => MLN_RESOURCE_KIND_GLYPHS,
        Kind::SpriteImage => MLN_RESOURCE_KIND_SPRITE_IMAGE,
        Kind::SpriteJSON => MLN_RESOURCE_KIND_SPRITE_JSON,
        Kind::Image => MLN_RESOURCE_KIND_IMAGE,
        Kind::Plugin => MLN_RESOURCE_KIND_PLUGIN,
    }
}

/// The requests that a route covers: kinds, and the start of their URLs.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Route {
    kinds: u32,
    url_prefix: String,
}

/// A resource provider's routes. Without routes, it serves every request.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Routes(Vec<Route>);

const _: () = assert!(core::mem::offset_of!(mln_resource_route, size) == 0);

impl Routes {
    /// Checks and copies a caller's `count` routes, stepping by each one's
    /// declared size, which a caller built against later headers may make
    /// larger. A route smaller than this library's struct, or whose size
    /// would misalign the next, is rejected.
    ///
    /// # Safety
    ///
    /// `routes` is null, or points to `count` readable routes, each of the
    /// size it declares, whose `url_prefix` is a valid view.
    unsafe fn copy(routes: *const mln_resource_route, count: usize) -> Result<Self, Error> {
        if count == 0 {
            return Ok(Self::default());
        }
        if routes.is_null() {
            return Err(Error::invalid_argument("routes must not be null with a nonzero route_count"));
        }
        let mut copied = Vec::with_capacity(count.min(1024));
        let mut cursor = routes;
        for index in 0..count {
            let reject = |reason: &str| Error::invalid_argument(format!("route {index} {reason}"));
            // SAFETY: the caller's contract makes the route readable, the
            // checks on the sizes before keep it aligned, and it starts with
            // its `size: u32`.
            let size = unsafe { cursor.cast::<u32>().read() } as usize;
            if size < size_of::<mln_resource_route>() || !size.is_multiple_of(align_of::<mln_resource_route>()) {
                return Err(reject("has an invalid size"));
            }
            // SAFETY: as above, and the route holds at least this struct.
            let route = unsafe { cursor.read() };
            // SAFETY: the caller's contract.
            let url_prefix = unsafe { buffer::text(route.url_prefix, "url_prefix") }
                .map_err(|_| reject("has an invalid url_prefix"))?;
            if route.kinds & !KNOWN_RESOURCE_KIND_FLAGS != 0 {
                return Err(reject("has unknown kind bits"));
            }
            // Zero kinds cover every kind.
            let kinds = if route.kinds == 0 { MLN_RESOURCE_KIND_FLAG_ALL } else { route.kinds };
            copied.push(Route { kinds, url_prefix: url_prefix.to_owned() });
            // SAFETY: the next route starts `size` bytes on, within the
            // caller's array, or just past its end after the last.
            cursor = unsafe { cursor.byte_add(size) };
        }
        Ok(Self(copied))
    }

    fn matches(&self, kind: Kind, url: &str) -> bool {
        let kind = abi_kind(kind);
        self.0.is_empty()
            || self
                .0
                .iter()
                .any(|route| kind < 32 && (route.kinds >> kind) & 1 != 0 && url.starts_with(&route.url_prefix))
    }
}

/// A request that the host holds a handle to, until it answers or releases
/// it.
struct RequestObject {
    request: parking_lot::Mutex<Option<ResourceRequest>>,
    /// Whether the request took a cancel callback, which it takes once.
    cancel_registered: AtomicBool,
}

static REQUESTS: HandleTable<RequestObject> = HandleTable::new(HandleKind::ResourceRequest);

/// Ends `handle`, which fails its request if no answer came first, as
/// `mln_handle_dispose()` does.
pub(crate) fn dispose(handle: mln_resource_request) -> Result<(), Error> {
    if let Some(object) = REQUESTS.retire(handle)? {
        let request = object.request.lock().take();
        drop(request);
    }
    Ok(())
}

/// A handle that a queued call carries: dropping the call before it runs
/// releases the request, so that a released queue fails it.
struct PendingHandle(mln_resource_request);

impl PendingHandle {
    /// The handle, which the host owns from here on.
    fn hand_over(self) -> mln_resource_request {
        let handle = self.0;
        core::mem::forget(self);
        handle
    }
}

impl Drop for PendingHandle {
    fn drop(&mut self) {
        let _ = dispose(self.0);
    }
}

fn unix_ms(timestamp: Timestamp) -> i64 {
    timestamp.secs_since_epoch().saturating_mul(1000)
}

/// The timestamp that `unix_ms` names, to the second, as the cache stores
/// them.
fn timestamp(unix_ms: i64) -> Timestamp {
    Timestamp::from_secs(unix_ms / 1000)
}

/// What a provider's callback learns of a request, owned so that a queued
/// call can lend it later.
struct RequestInfo {
    fields: u32,
    requested_url: LentText,
    kind: u32,
    loading_method: u32,
    priority: u32,
    usage: u32,
    storage_policy: u32,
    range: mln_resource_range,
    prior_modified_unix_ms: i64,
    prior_expires_unix_ms: i64,
    prior_etag: LentText,
    prior_data: Option<mln_engine::storage::Data>,
}

impl RequestInfo {
    fn new(resource: &Resource) -> Self {
        let mut fields = 0;
        let mut flag = |set: bool, bit: u32| {
            if set {
                fields |= bit;
            }
        };
        let prior = resource.prior.as_ref();
        let prior_modified = prior.and_then(|p| p.modified);
        let prior_expires = prior.and_then(|p| p.caching.expires);
        let prior_etag = prior.and_then(|p| p.etag.as_deref()).unwrap_or_default();
        let prior_data = prior.and_then(|p| p.withheld.clone());
        flag(resource.data_range.is_some(), MLN_RESOURCE_REQUEST_RANGE);
        flag(prior_modified.is_some(), MLN_RESOURCE_REQUEST_PRIOR_MODIFIED);
        flag(prior_expires.is_some(), MLN_RESOURCE_REQUEST_PRIOR_EXPIRES);
        let (start, end) = resource.data_range.unwrap_or_default();
        Self {
            fields,
            requested_url: LentText::new(&resource.url),
            kind: abi_kind(resource.kind),
            loading_method: match resource.loading_method {
                LoadingMethod::CacheOnly => MLN_RESOURCE_LOADING_METHOD_CACHE_ONLY,
                LoadingMethod::NetworkOnly => MLN_RESOURCE_LOADING_METHOD_NETWORK_ONLY,
                LoadingMethod::All => MLN_RESOURCE_LOADING_METHOD_ALL,
            },
            priority: match resource.priority {
                Priority::Regular => MLN_RESOURCE_PRIORITY_REGULAR,
                Priority::Low => MLN_RESOURCE_PRIORITY_LOW,
            },
            usage: match resource.usage {
                Usage::Online => MLN_RESOURCE_USAGE_ONLINE,
                Usage::Offline => MLN_RESOURCE_USAGE_OFFLINE,
            },
            storage_policy: match resource.storage_policy {
                StoragePolicy::Permanent => MLN_RESOURCE_STORAGE_POLICY_PERMANENT,
                StoragePolicy::Volatile => MLN_RESOURCE_STORAGE_POLICY_VOLATILE,
            },
            range: mln_resource_range { start, end },
            prior_modified_unix_ms: prior_modified.map_or(0, unix_ms),
            prior_expires_unix_ms: prior_expires.map_or(0, unix_ms),
            prior_etag: LentText::new(prior_etag),
            prior_data,
        }
    }

    /// The header's view, valid while `self` is.
    fn view(&self) -> mln_resource_request_info {
        let prior_data = self.prior_data.as_deref().map_or(&[][..], Vec::as_slice);
        mln_resource_request_info {
            size: size_of::<mln_resource_request_info>() as u32,
            fields: self.fields,
            requested_url: self.requested_url.view(),
            kind: self.kind,
            loading_method: self.loading_method,
            priority: self.priority,
            usage: self.usage,
            storage_policy: self.storage_policy,
            range: self.range,
            prior_modified_unix_ms: self.prior_modified_unix_ms,
            prior_expires_unix_ms: self.prior_expires_unix_ms,
            prior_etag: self.prior_etag.view(),
            prior_data: if prior_data.is_empty() { core::ptr::null() } else { prior_data.as_ptr() },
            prior_data_size: prior_data.len(),
        }
    }
}

type ProviderCallback = unsafe extern "C" fn(*mut c_void, *const mln_resource_request_info, mln_resource_request);

/// A host's `mln_resource_provider`.
struct HostProvider {
    registration: Arc<Registration>,
    callback: ProviderCallback,
    routes: Routes,
}

impl ResourceProvider for HostProvider {
    fn serves(&self, kind: Kind, url: &str) -> bool {
        self.routes.matches(kind, url)
    }

    fn request(&self, request: ResourceRequest) {
        let info = RequestInfo::new(request.resource());
        let object = Arc::new(RequestObject {
            request: parking_lot::Mutex::new(Some(request)),
            cancel_registered: AtomicBool::new(false),
        });
        // A full table drops the request, which fails it.
        let Ok(handle) = REQUESTS.insert(object) else { return };
        let pending = PendingHandle(handle);
        let callback = self.callback;
        self.registration.deliver(move |user_data| {
            let handle = pending.hand_over();
            let info = info.view();
            // SAFETY: the host's provider callback, with its user data, a
            // request view that outlives the call, and the handle it owns.
            unsafe { callback(user_data.get(), &raw const info, handle) };
        });
    }
}

/// `mln_runtime_set_resource_provider()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_runtime_set_resource_provider(
    runtime: mln_runtime,
    provider: *const mln_resource_provider,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        let object = runtime::resolve(runtime)?;
        if provider.is_null() {
            // SAFETY: the caller's contract.
            let pending = unsafe { PendingCompletion::optional(completion) }?;
            object.runtime.clear_resource_provider(runtime::command_reply(pending))?;
            return Ok(());
        }
        // SAFETY: the caller's contract.
        let provider = unsafe { abi::read_sized(provider) }?;
        let (callback, registration) = Registration::new(
            "provider",
            provider.callback,
            provider.user_data,
            provider.release_user_data,
            provider.queue,
        )?;
        let registration = Arc::new(registration);
        // SAFETY: the caller's contract.
        let routes = unsafe { Routes::copy(provider.routes, provider.route_count) }?;
        // SAFETY: the caller's contract.
        let pending = unsafe { PendingCompletion::optional(completion) }?;
        // The runtime owns the user data from before the command goes out,
        // since it may replace the provider, and drop it, before this call
        // returns.
        let claim = registration.claim();
        let command = object.runtime.set_resource_provider(
            HostProvider { registration: Arc::clone(&registration), callback, routes },
            runtime::command_reply(pending),
        );
        if command.is_ok() {
            claim.commit();
        } else {
            drop(claim);
        }
        command.map_err(Error::from)
    })
}

fn error_reason(reason: mln_resource_error_reason) -> Option<Reason> {
    match reason {
        crate::generated::types::MLN_RESOURCE_ERROR_REASON_OTHER => Some(Reason::Other),
        MLN_RESOURCE_ERROR_REASON_NOT_FOUND => Some(Reason::NotFound),
        MLN_RESOURCE_ERROR_REASON_SERVER => Some(Reason::Server),
        MLN_RESOURCE_ERROR_REASON_CONNECTION => Some(Reason::Connection),
        MLN_RESOURCE_ERROR_REASON_RATE_LIMIT => Some(Reason::RateLimit),
        _ => None,
    }
}

/// The library's error for a reason the headers name, `Other` for any other.
pub(crate) fn resource_error(
    reason: mln_resource_error_reason,
    message: String,
    retry_after: Option<Timestamp>,
) -> ResourceError {
    ResourceError::with_retry_after(error_reason(reason).unwrap_or(Reason::Other), message, retry_after)
}

/// Whether the headers name `reason`.
pub(crate) fn is_error_reason(reason: mln_resource_error_reason) -> bool {
    error_reason(reason).is_some()
}

fn failed(message: &str) -> Response {
    Response::error(ResourceError::new(Reason::Other, message))
}

/// What a host's answer to a resource request does.
#[derive(Debug)]
enum HostAnswer {
    Respond(Response),
    PassThrough,
}

/// What a host's answer does: hands the request back to the library, or
/// responds with the response that it describes.
///
/// A malformed view in it, or too small a `size`, refuses the answer. A
/// response whose contents the library can't take, such as unknown `fields`
/// bits or status, becomes a failure that names what is wrong.
///
/// # Safety
///
/// `response` is null or points to a readable `mln_resource_response` of the
/// `size` it declares, whose views are valid.
unsafe fn host_answer(response: *const mln_resource_response) -> Result<HostAnswer, Error> {
    if response.is_null() {
        return Err(Error::invalid_argument("response must not be null"));
    }
    // SAFETY: non-null, and the caller's contract.
    let size = unsafe { (&raw const (*response).size).read() } as usize;
    if size < size_of::<mln_resource_response>() {
        return Err(Error::invalid_argument("mln_resource_response.size is too small"));
    }
    // SAFETY: the size covers every member.
    if unsafe { (&raw const (*response).status).read() } == MLN_RESOURCE_RESPONSE_STATUS_PASS_THROUGH {
        return Ok(HostAnswer::PassThrough);
    }
    // The size covers every member, so each is readable. `must_revalidate`
    // is read as a byte, since a host may store any value in a C `bool`.
    // SAFETY: as above.
    let (fields, status, reason, bytes, byte_count, error_message, must_revalidate, etag) = unsafe {
        (
            (&raw const (*response).fields).read(),
            (&raw const (*response).status).read(),
            (&raw const (*response).error_reason).read(),
            (&raw const (*response).bytes).read(),
            (&raw const (*response).byte_count).read(),
            (&raw const (*response).error_message).read(),
            (&raw const (*response).must_revalidate).cast::<u8>().read() != 0,
            (&raw const (*response).etag).read(),
        )
    };
    // SAFETY: as above.
    let (modified, expires, retry_after, no_store) = unsafe {
        (
            (&raw const (*response).modified_unix_ms).read(),
            (&raw const (*response).expires_unix_ms).read(),
            (&raw const (*response).retry_after_unix_ms).read(),
            (&raw const (*response).no_store).cast::<u8>().read() != 0,
        )
    };
    // SAFETY: the caller's contract.
    let etag = unsafe { buffer::text(etag, "etag") }?;
    // SAFETY: the caller's contract.
    let error_message = unsafe { buffer::text(error_message, "error_message") }?;

    if fields & !KNOWN_RESOURCE_RESPONSE_FIELDS != 0 {
        return Ok(HostAnswer::Respond(failed("mln_resource_response.fields contains unknown bits")));
    }
    if !(MLN_RESOURCE_RESPONSE_STATUS_OK..=MLN_RESOURCE_RESPONSE_STATUS_NOT_MODIFIED).contains(&status) {
        return Ok(HostAnswer::Respond(failed("resource provider returned an unknown response status")));
    }
    if byte_count != 0 && bytes.is_null() {
        return Ok(HostAnswer::Respond(failed("resource provider returned a null byte buffer")));
    }
    let set = |bit: u32, unix_ms: i64| (fields & bit != 0).then(|| timestamp(unix_ms));
    let body = match status {
        MLN_RESOURCE_RESPONSE_STATUS_OK => {
            let bytes = if byte_count == 0 {
                Vec::new()
            } else {
                // SAFETY: non-null, and the caller's contract makes `byte_count`
                // bytes readable.
                unsafe { core::slice::from_raw_parts(bytes, byte_count) }.to_vec()
            };
            ResponseBody::Data(Arc::new(bytes))
        }
        MLN_RESOURCE_RESPONSE_STATUS_NO_CONTENT => ResponseBody::NoContent,
        MLN_RESOURCE_RESPONSE_STATUS_NOT_MODIFIED => ResponseBody::NotModified,
        MLN_RESOURCE_RESPONSE_STATUS_ERROR => {
            let message = if error_message.is_empty() { "resource provider failed" } else { error_message };
            let retry_after = set(MLN_RESOURCE_RESPONSE_RETRY_AFTER, retry_after);
            ResponseBody::Error(Box::new(resource_error(reason, message.to_owned(), retry_after)))
        }
        _ => return Ok(HostAnswer::Respond(failed("resource provider returned an unknown response status"))),
    };
    let mut native = Response::no_content();
    native.body = body;
    native.modified = set(MLN_RESOURCE_RESPONSE_MODIFIED, modified);
    native.etag = (!etag.is_empty()).then(|| etag.to_owned());
    native.caching = Caching { expires: set(MLN_RESOURCE_RESPONSE_EXPIRES, expires), must_revalidate };
    native.no_store = no_store;
    Ok(HostAnswer::Respond(native))
}

/// Ends `handle` with `answer`, which the request refuses once the library
/// cancelled it.
fn answer(
    handle: mln_resource_request,
    answer: impl FnOnce(ResourceRequest) -> Result<(), mln_style::error::Error>,
) -> Result<(), Error> {
    let object = REQUESTS.remove(handle)?;
    let request = object.request.lock().take();
    let request = request.ok_or_else(|| Error::invalid_state("the resource request was answered"))?;
    answer(request).map_err(Error::from)
}

/// `mln_resource_request_complete()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_resource_request_complete(
    handle: mln_resource_request,
    response: *const mln_resource_response,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    let status = export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let answer_to_send = unsafe { host_answer(response) }?;
        answer(handle, |request| match answer_to_send {
            HostAnswer::Respond(response) => request.respond(response),
            HostAnswer::PassThrough => request.pass_through(),
        })
    });
    if status != MLN_STATUS_OK {
        let _ = dispose(handle);
    }
    status
}

/// `mln_resource_request_is_cancelled()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_resource_request_is_cancelled(
    handle: mln_resource_request,
    out_cancelled: *mut bool,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, non_null(out_cancelled), {
        let object = REQUESTS.get(handle)?;
        let cancelled = object.request.lock().as_ref().is_none_or(ResourceRequest::is_cancelled);
        // SAFETY: non-null, and the caller's contract.
        unsafe { out_cancelled.write(cancelled) };
        Ok(())
    })
}

/// `mln_resource_request_set_cancel_callback()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_resource_request_set_cancel_callback(
    handle: mln_resource_request,
    handler: *const mln_resource_request_cancel_handler,
    out_cancelled: *mut bool,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let handler = unsafe { abi::read_sized(handler) }?;
        if out_cancelled.is_null() {
            return Err(Error::invalid_argument("out_cancelled must not be null"));
        }
        let (callback, registration) = Registration::new(
            "cancel handler",
            handler.callback,
            handler.user_data,
            handler.release_user_data,
            handler.queue,
        )?;
        let registration = Arc::new(registration);
        let object = REQUESTS.get(handle)?;
        if object.cancel_registered.swap(true, Ordering::AcqRel) {
            return Err(Error::invalid_state("the resource request has a cancel callback already"));
        }
        let cancel = Arc::clone(&registration);
        let on_cancel = move || {
            cancel.deliver(move |user_data| {
                // SAFETY: the host's cancel callback, with its user data and
                // the handle it borrows.
                unsafe { callback(user_data.get(), handle) };
            });
            // The registration releases its user data as the callback
            // returns, or in the queue's dispatch after it.
            drop(cancel);
        };
        let registered = match object.request.lock().as_ref() {
            Some(request) => request.on_cancel(on_cancel),
            None => Err(mln_style::error::Error::invalid_state("the resource request was answered")),
        };
        let cancelled = match registered {
            Ok(()) => {
                // A cancel that already ran holds the registration until
                // this accepts it, and its release waits for that.
                registration.accept();
                false
            }
            // The callback never runs, and the user data stays with the
            // caller.
            Err(error) if error.kind == mln_style::error::ErrorKind::Cancelled => true,
            Err(error) => return Err(error.into()),
        };
        // SAFETY: non-null, and the caller's contract.
        unsafe { out_cancelled.write(cancelled) };
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generated::types::MLN_STATUS_INVALID_ARGUMENT;

    #[test]
    fn request_handles_reject_the_null_handle() {
        let mut cancelled = false;
        let answer = response();
        // SAFETY: local arguments and null diagnostics.
        unsafe {
            assert_eq!(
                mln_resource_request_complete(0, &raw const answer, core::ptr::null_mut()),
                MLN_STATUS_INVALID_ARGUMENT
            );
            assert_eq!(
                mln_resource_request_is_cancelled(0, &raw mut cancelled, core::ptr::null_mut()),
                MLN_STATUS_INVALID_ARGUMENT
            );
        }
    }

    fn response() -> mln_resource_response {
        mln_resource_response {
            size: size_of::<mln_resource_response>() as u32,
            // SAFETY: zeros are a valid response.
            ..unsafe { core::mem::zeroed() }
        }
    }

    /// The response that `answer` responds with.
    ///
    /// # Safety
    ///
    /// As for [`host_answer`].
    unsafe fn host_response(answer: *const mln_resource_response) -> Result<Response, Error> {
        // SAFETY: the caller's contract.
        match unsafe { host_answer(answer) }? {
            HostAnswer::Respond(response) => Ok(response),
            HostAnswer::PassThrough => panic!("the answer passes the request through"),
        }
    }

    #[test]
    fn a_pass_through_ignores_the_rest_of_the_response() {
        let etag = b"a\0b";
        let answer = mln_resource_response {
            status: MLN_RESOURCE_RESPONSE_STATUS_PASS_THROUGH,
            fields: u32::MAX,
            etag: crate::generated::types::mln_buffer_view { data: etag.as_ptr().cast(), size: etag.len() },
            ..response()
        };
        // SAFETY: a local response.
        assert!(matches!(unsafe { host_answer(&raw const answer) }, Ok(HostAnswer::PassThrough)));
    }

    #[test]
    fn a_response_carries_what_its_fields_set() {
        let body = b"tile";
        let answer = mln_resource_response {
            fields: MLN_RESOURCE_RESPONSE_MODIFIED,
            bytes: body.as_ptr(),
            byte_count: body.len(),
            modified_unix_ms: 1_700_000_000_999,
            expires_unix_ms: 5,
            ..response()
        };
        // SAFETY: a local response.
        let native = unsafe { host_response(&raw const answer) }.unwrap();
        assert_eq!(native.data().map(|d| d.as_slice()), Some(&body[..]));
        assert_eq!(native.modified, Some(Timestamp::from_secs(1_700_000_000)));
        assert_eq!(native.caching.expires, None);
        assert!(!native.is_error());

        let error = mln_resource_response {
            status: MLN_RESOURCE_RESPONSE_STATUS_ERROR,
            error_reason: MLN_RESOURCE_ERROR_REASON_RATE_LIMIT,
            fields: MLN_RESOURCE_RESPONSE_RETRY_AFTER,
            retry_after_unix_ms: 2000,
            ..response()
        };
        // SAFETY: a local response.
        let failure = unsafe { host_response(&raw const error) }.unwrap();
        assert_eq!(
            failure.error_ref().unwrap(),
            &ResourceError::with_retry_after(
                Reason::RateLimit,
                "resource provider failed",
                Some(Timestamp::from_secs(2))
            )
        );
    }

    #[test]
    fn a_response_carries_its_caching_rules() {
        let answer = mln_resource_response {
            fields: MLN_RESOURCE_RESPONSE_EXPIRES,
            expires_unix_ms: 1_000,
            must_revalidate: true,
            no_store: true,
            ..response()
        };
        // SAFETY: a local response.
        let native = unsafe { host_response(&raw const answer) }.unwrap();
        assert_eq!(native.caching, Caching { expires: Some(Timestamp::from_secs(1)), must_revalidate: true });
        assert!(native.no_store);

        let unset = mln_resource_response { expires_unix_ms: 1_000, ..response() };
        // SAFETY: a local response.
        let native = unsafe { host_response(&raw const unset) }.unwrap();
        assert_eq!(native.caching, Caching::default());
        assert!(!native.no_store);
    }

    #[test]
    fn a_malformed_response_is_refused_or_fails_its_request() {
        let etag = b"a\0b";
        let refused = mln_resource_response {
            etag: crate::generated::types::mln_buffer_view { data: etag.as_ptr().cast(), size: etag.len() },
            ..response()
        };
        // SAFETY: local responses.
        unsafe {
            assert_eq!(host_response(&raw const refused).unwrap_err().status(), MLN_STATUS_INVALID_ARGUMENT);
            assert_eq!(host_response(core::ptr::null()).unwrap_err().status(), MLN_STATUS_INVALID_ARGUMENT);
            let small = mln_resource_response { size: 4, ..response() };
            assert_eq!(host_response(&raw const small).unwrap_err().status(), MLN_STATUS_INVALID_ARGUMENT);
            let unknown = mln_resource_response { status: 9, ..response() };
            let unknown_res = host_response(&raw const unknown).unwrap();
            assert_eq!(
                unknown_res.error_ref().unwrap().message,
                "resource provider returned an unknown response status"
            );
            let null = mln_resource_response { byte_count: 3, ..response() };
            assert_eq!(
                host_response(&raw const null).unwrap().error_ref().unwrap().message,
                "resource provider returned a null byte buffer"
            );
        }
    }
}
