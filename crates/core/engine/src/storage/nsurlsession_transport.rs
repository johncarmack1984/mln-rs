//! `NSURLSession` as the `HttpTransport` on Apple platforms: the system's
//! TLS, trust store, proxy settings and HTTP/2 instead of ureq's.
//!
//! The session follows redirects itself and has no URL cache (the ambient
//! cache is the file source's own). It sends the request headers the ureq
//! transport sends (`Range`, `If-None-Match` or `If-Modified-Since`,
//! `Accept`, `User-Agent`), plus `Accept-Encoding:
//! identity` with a `Range`, since a range of a compressed body can't be
//! decompressed. The response headers the file source reads go to the
//! `Transfer`; `NSHTTPURLResponse` joins a header's lines with commas.
//! Errors map to `Reason`s by their `NSURLErrorDomain` code, with the
//! `NSError`'s localized description as the message.
//!
//! The host's headers (`TransferRequest::headers`) go with the request too.
//! The session's delegate drops them from a redirect that leaves the origin,
//! rebuilding the transport's own headers (including default `Accept` and
//! `User-Agent`) from the resource.

#![expect(unsafe_code, reason = "Foundation through objc2 is the FFI here")]

use std::sync::Arc;

use block2::DynBlock;
use mln_style::hash::HashMap;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{NSObject, NSObjectProtocol, ProtocolObject};
use objc2::{AnyThread, DefinedClass, define_class, msg_send};
use objc2_foundation::{
    NSData, NSError, NSHTTPURLResponse, NSInteger, NSMutableURLRequest, NSString, NSUInteger, NSURL,
    NSURLErrorBadServerResponse, NSURLErrorCallIsActive, NSURLErrorCannotConnectToHost, NSURLErrorCannotFindHost,
    NSURLErrorDNSLookupFailed, NSURLErrorDataNotAllowed, NSURLErrorInternationalRoamingOff,
    NSURLErrorNetworkConnectionLost, NSURLErrorNotConnectedToInternet, NSURLErrorTimedOut, NSURLRequest,
    NSURLRequestCachePolicy, NSURLResponse, NSURLSession, NSURLSessionConfiguration, NSURLSessionDataDelegate,
    NSURLSessionDataTask, NSURLSessionDelegate, NSURLSessionResponseDisposition, NSURLSessionTask,
    NSURLSessionTaskDelegate,
};
use parking_lot::Mutex;

use crate::exec::panic;
use crate::log_target;
use crate::storage::http_transport::{
    HttpTransport, RawResponse, TransferRequest, build_request_headers, range_ignored, range_not_supported_error,
    same_origin,
};
use crate::storage::response::{Reason, ResourceError};

/// How long a transfer may go without receiving data before it fails with
/// a timeout: bounds a stalled connection or handshake without capping a
/// slow download that still progresses (`NSURLSession`'s default is 60 s).
const IDLE_TIMEOUT_SECONDS: f64 = 30.0;

/// `MLNNetworkConfiguration`'s limit (`NSURLSession`'s default is 6).
const MAXIMUM_CONNECTIONS_PER_HOST: NSInteger = 8;

/// The response headers a `Response` reads.
const RESPONSE_HEADERS: [&str; 10] = [
    "Last-Modified",
    "ETag",
    "Cache-Control",
    "Expires",
    "Date",
    "Age",
    "Retry-After",
    "X-Rate-Limit-Reset",
    "Content-Type",
    "Content-Range",
];

/// State for one in-flight `NSURLSessionDataTask`, tracked by its
/// `taskIdentifier` across the delegate's callbacks.
struct ActiveTask {
    request: TransferRequest,
    status: Option<i64>,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    /// Set when `didReceiveResponse` cancels the task; `didCompleteWithError`
    /// delivers this error instead of the resulting `NSURLErrorCancelled`.
    rejected: Option<Box<ResourceError>>,
}

impl ActiveTask {
    fn new(request: TransferRequest) -> Self {
        Self { request, status: None, headers: Vec::new(), body: Vec::new(), rejected: None }
    }
}

type TaskMap = Arc<Mutex<HashMap<NSUInteger, ActiveTask>>>;

struct DelegateState {
    user_agent: Arc<str>,
    tasks: TaskMap,
}

define_class!(
    /// The session's delegate: drops the host's headers on a cross-origin
    /// redirect (restoring the default `User-Agent`), cancels a ranged
    /// request whose response is 200 before the body transfers, and buffers
    /// the body of allowed responses.
    #[unsafe(super(NSObject))]
    #[ivars = DelegateState]
    struct SessionDelegate;

    unsafe impl NSObjectProtocol for SessionDelegate {}

    unsafe impl NSURLSessionDelegate for SessionDelegate {}

    unsafe impl NSURLSessionTaskDelegate for SessionDelegate {
        #[unsafe(method(URLSession:task:willPerformHTTPRedirection:newRequest:completionHandler:))]
        fn will_perform_http_redirection(
            &self,
            _session: &NSURLSession,
            task: &NSURLSessionTask,
            response: &NSHTTPURLResponse,
            request: &NSURLRequest,
            completion_handler: &DynBlock<dyn Fn(*mut NSURLRequest)>,
        ) {
            enum Redirect {
                Original,
                Rewritten(Retained<NSMutableURLRequest>),
                Stop,
            }

            let redirect = match panic::catch(|| {
                let absolute =
                    |url: Option<Retained<NSURL>>| url.and_then(|url| url.absoluteString()).map(|url| url.to_string());
                let (from, to) = (absolute(response.URL()), absolute(request.URL()));
                if let (Some(from), Some(to)) = (&from, &to)
                    && same_origin(from, to)
                {
                    return Redirect::Original;
                }
                match request.URL() {
                    Some(url) => {
                        let headers = {
                            let tasks = self.ivars().tasks.lock();
                            let Some(active) = tasks.get(&task.taskIdentifier()) else {
                                return Redirect::Stop;
                            };
                            build_request_headers(active.request.resource(), &[], Some(&self.ivars().user_agent))
                        };
                        let redirect = NSMutableURLRequest::requestWithURL(&url);
                        for (name, value) in &headers {
                            redirect.setValue_forHTTPHeaderField(
                                Some(&NSString::from_str(value)),
                                &NSString::from_str(name),
                            );
                        }
                        Redirect::Rewritten(redirect)
                    }
                    // Nil: the task finishes with the redirect itself.
                    None => Redirect::Stop,
                }
            }) {
                Ok(redirect) => redirect,
                Err(message) => {
                    tracing::error!(
                        target: log_target::HTTP_REQUEST,
                        error = %message,
                        "NSURLSession redirect callback panicked"
                    );
                    Redirect::Stop
                }
            };
            match redirect {
                Redirect::Original => completion_handler.call((std::ptr::from_ref(request).cast_mut(),)),
                Redirect::Rewritten(redirect) => {
                    completion_handler.call((Retained::as_ptr(&redirect).cast::<NSURLRequest>().cast_mut(),));
                }
                Redirect::Stop => completion_handler.call((std::ptr::null_mut(),)),
            }
        }

        #[unsafe(method(URLSession:task:didCompleteWithError:))]
        fn did_complete_with_error(&self, _session: &NSURLSession, task: &NSURLSessionTask, error: Option<&NSError>) {
            if let Err(message) = panic::catch(|| {
                let Some(active) = self.ivars().tasks.lock().remove(&task.taskIdentifier()) else {
                    return;
                };
                let result = if let Some(error) = active.rejected {
                    Err(error)
                } else if let Some(error) = error {
                    Err(Box::new(ResourceError::new(reason(error.code()), error.localizedDescription().to_string())))
                } else if let Some(status) = active.status {
                    Ok(RawResponse { status, headers: active.headers, body: Ok(active.body), stale: false })
                } else {
                    Err(Box::new(ResourceError::new(Reason::Other, "Response class is not NSHTTPURLResponse")))
                };
                // After a caller cancel (NSURLErrorCancelled), `finish` drops
                // the result.
                active.request.finish(result);
            }) {
                tracing::error!(
                    target: log_target::HTTP_REQUEST,
                    error = %message,
                    "NSURLSession completion callback panicked"
                );
            }
        }
    }

    unsafe impl NSURLSessionDataDelegate for SessionDelegate {
        #[unsafe(method(URLSession:dataTask:didReceiveResponse:completionHandler:))]
        fn did_receive_response(
            &self,
            _session: &NSURLSession,
            data_task: &NSURLSessionDataTask,
            response: &NSURLResponse,
            completion_handler: &DynBlock<dyn Fn(NSURLSessionResponseDisposition)>,
        ) {
            let disposition = match panic::catch(|| {
                let mut tasks = self.ivars().tasks.lock();
                if let Some(active) = tasks.get_mut(&data_task.taskIdentifier()) {
                    if let Some(http) = response.downcast_ref::<NSHTTPURLResponse>() {
                        let status = i64::try_from(http.statusCode()).unwrap_or(0);
                        if range_ignored(active.request.resource(), status) {
                            active.rejected = Some(Box::new(range_not_supported_error()));
                            NSURLSessionResponseDisposition::Cancel
                        } else {
                            active.status = Some(status);
                            active.headers = response_headers(http);
                            active.body.clear();
                            NSURLSessionResponseDisposition::Allow
                        }
                    } else {
                        active.rejected = Some(Box::new(ResourceError::new(
                            Reason::Other,
                            "Response class is not NSHTTPURLResponse",
                        )));
                        NSURLSessionResponseDisposition::Cancel
                    }
                } else {
                    NSURLSessionResponseDisposition::Cancel
                }
            }) {
                Ok(disposition) => disposition,
                Err(message) => {
                    tracing::error!(
                        target: log_target::HTTP_REQUEST,
                        error = %message,
                        "NSURLSession response callback panicked"
                    );
                    NSURLSessionResponseDisposition::Cancel
                }
            };
            completion_handler.call((disposition,));
        }

        #[unsafe(method(URLSession:dataTask:didReceiveData:))]
        fn did_receive_data(&self, _session: &NSURLSession, data_task: &NSURLSessionDataTask, data: &NSData) {
            if let Err(message) = panic::catch(|| {
                let mut tasks = self.ivars().tasks.lock();
                if let Some(active) = tasks.get_mut(&data_task.taskIdentifier())
                    && matches!(active.status, Some(200 | 206))
                {
                    if active.body.try_reserve(data.len()).is_err() {
                        active.rejected =
                            Some(Box::new(ResourceError::new(Reason::Other, "Out of memory reading HTTP response")));
                        drop(tasks);
                        data_task.cancel();
                        return;
                    }
                    // SAFETY: `body` is pre-reserved so `extend_from_slice`
                    // doesn't allocate while the slice borrows `data`, and
                    // `NSURLSession` doesn't mutate `data` during this callback.
                    active.body.extend_from_slice(unsafe { data.as_bytes_unchecked() });
                }
            }) {
                tracing::error!(
                    target: log_target::HTTP_REQUEST,
                    error = %message,
                    "NSURLSession data callback panicked"
                );
                data_task.cancel();
            }
        }
    }
);

impl SessionDelegate {
    fn new(user_agent: Arc<str>, tasks: TaskMap) -> Retained<Self> {
        let this = Self::alloc().set_ivars(DelegateState { user_agent, tasks });
        // SAFETY: NSObject's designated initializer.
        unsafe { msg_send![super(this), init] }
    }
}

/// One `NSURLSession` for the file source's transfers, which run on the
/// session's own threads. Dropping the transport lets the transfers in
/// flight finish, then releases the session.
pub(crate) struct NSURLSessionTransport {
    session: Retained<NSURLSession>,
    tasks: TaskMap,
    user_agent: Arc<str>,
}

impl NSURLSessionTransport {
    pub(crate) fn new(user_agent: Arc<str>) -> Self {
        autoreleasepool(|_| {
            let configuration = NSURLSessionConfiguration::defaultSessionConfiguration();
            configuration.setURLCache(None);
            configuration.setRequestCachePolicy(NSURLRequestCachePolicy::ReloadIgnoringLocalCacheData);
            configuration.setTimeoutIntervalForRequest(IDLE_TIMEOUT_SECONDS);
            configuration.setHTTPMaximumConnectionsPerHost(MAXIMUM_CONNECTIONS_PER_HOST);
            let tasks: TaskMap = Arc::default();
            let delegate = SessionDelegate::new(Arc::clone(&user_agent), Arc::clone(&tasks));
            // SAFETY: the session makes its own serial delegate queue, on
            // which every delegate callback runs.
            let session = unsafe {
                NSURLSession::sessionWithConfiguration_delegate_delegateQueue(
                    &configuration,
                    Some(ProtocolObject::from_ref(&*delegate)),
                    None,
                )
            };
            NSURLSessionTransport { session, tasks, user_agent }
        })
    }
}

impl Drop for NSURLSessionTransport {
    fn drop(&mut self) {
        // A session stays alive until it is invalidated.
        self.session.finishTasksAndInvalidate();
    }
}

impl HttpTransport for NSURLSessionTransport {
    fn start(&self, request: TransferRequest) {
        if request.is_cancelled() {
            return;
        }
        autoreleasepool(|_| {
            let Some(url_request) = url_request(&request, &self.user_agent) else {
                request.finish(Err(Box::new(ResourceError::new(Reason::Other, "Invalid URL"))));
                return;
            };

            // The task, for the cancel handler, which has to be set before
            // `tasks` takes `request`.
            let slot = Arc::new(Mutex::new(TaskSlot::default()));
            request.set_cancel_handler({
                let slot = Arc::clone(&slot);
                move || {
                    let mut slot = slot.lock();
                    slot.cancelled = true;
                    if let Some(task) = slot.task.take() {
                        task.cancel();
                    }
                }
            });

            let task = self.session.dataTaskWithRequest(&url_request);
            let task_id = task.taskIdentifier();
            self.tasks.lock().insert(task_id, ActiveTask::new(request));
            {
                let mut slot = slot.lock();
                if slot.cancelled {
                    self.tasks.lock().remove(&task_id);
                    task.cancel();
                    return;
                }
                slot.task = Some(task.clone());
            }
            task.resume();
        });
    }
}

/// A transfer's task, until its request is dropped.
#[derive(Default)]
struct TaskSlot {
    task: Option<Retained<NSURLSessionDataTask>>,
    cancelled: bool,
}

/// The request for `request`'s resource, with the headers it sends. `None`
/// when NSURL can't parse the URL.
fn url_request(request: &TransferRequest, user_agent: &str) -> Option<Retained<NSMutableURLRequest>> {
    let url = NSURL::URLWithString(&NSString::from_str(&request.resource().url))?;
    let url_request = NSMutableURLRequest::requestWithURL(&url);
    for (name, value) in build_request_headers(request.resource(), request.headers(), Some(user_agent)) {
        url_request.setValue_forHTTPHeaderField(Some(&NSString::from_str(&value)), &NSString::from_str(&name));
    }
    Some(url_request)
}

/// The response headers a `Response` reads, from `response`.
fn response_headers(response: &NSHTTPURLResponse) -> Vec<(String, String)> {
    RESPONSE_HEADERS
        .iter()
        .filter_map(|&name| {
            let value = response.valueForHTTPHeaderField(&NSString::from_str(name))?;
            Some((name.to_owned(), value.to_string()))
        })
        .collect()
}

/// The `NSURLErrorDomain` codes that are `Reason::Connection`s.
const CONNECTION_ERRORS: [NSInteger; 9] = [
    NSURLErrorNetworkConnectionLost,
    NSURLErrorCannotFindHost,
    NSURLErrorCannotConnectToHost,
    NSURLErrorDNSLookupFailed,
    NSURLErrorNotConnectedToInternet,
    NSURLErrorInternationalRoamingOff,
    NSURLErrorCallIsActive,
    NSURLErrorDataNotAllowed,
    NSURLErrorTimedOut,
];

/// The `Reason` for an `NSURLErrorDomain` code.
fn reason(code: NSInteger) -> Reason {
    if code == NSURLErrorBadServerResponse {
        // 5xx errors
        Reason::Server
    } else if CONNECTION_ERRORS.contains(&code) {
        Reason::Connection
    } else {
        Reason::Other
    }
}
