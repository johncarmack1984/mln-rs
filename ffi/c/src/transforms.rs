//! `runtime.h`'s resource transform: the host's callback that rewrites a
//! network request's URL, adds HTTP headers to it, or fails it, and the
//! request handles it answers through.

use core::ffi::c_void;
use std::sync::Arc;

use mln_engine::storage::ResourceError;
use mln_engine::storage::chrono::Timestamp;
use mln_engine::storage::resource::Kind;
use mln_engine::storage::resource_transform::{FinishedCallback, TransformResult, Transformed};
use mln_engine::storage::response::Reason;
use parking_lot::Mutex;

use crate::buffer::{self, LentText};
use crate::callback::Registration;
use crate::completion::PendingCompletion;
use crate::error::Error;
use crate::generated::abi::KNOWN_RESOURCE_TRANSFORM_ERROR_FIELDS;
use crate::generated::types::{
    MLN_RESOURCE_TRANSFORM_ERROR_RETRY_AFTER, MLN_STATUS_OK, mln_buffer_view, mln_completion, mln_diagnostic,
    mln_resource_kind, mln_resource_transform, mln_resource_transform_error, mln_resource_transform_request,
    mln_resource_transform_response, mln_runtime, mln_status,
};
use crate::handles::{HandleKind, HandleTable};
use crate::resources::abi_kind;
use crate::{abi, resources, runtime};

/// A transform's request that waits for the host's answer.
struct TransformRequest(Mutex<Option<FinishedCallback>>);

impl Drop for TransformRequest {
    fn drop(&mut self) {
        if let Some(finished) = self.0.get_mut().take() {
            finished(Err(ResourceError::new(
                Reason::Other,
                "the resource transform released the request without an answer",
            )));
        }
    }
}

static TRANSFORM_REQUESTS: HandleTable<TransformRequest> = HandleTable::new(HandleKind::ResourceTransformRequest);

/// Ends `request`, which fails it if no answer came first, as
/// `mln_handle_dispose()` does.
pub(crate) fn dispose(request: mln_resource_transform_request) -> Result<(), Error> {
    TRANSFORM_REQUESTS.retire(request).map(drop)
}

/// A handle that a queued call carries: dropping the call before it runs
/// releases the request, so that a released queue fails it.
struct PendingRequest(mln_resource_transform_request);

impl PendingRequest {
    /// The handle, which the host owns from here on.
    fn hand_over(self) -> mln_resource_transform_request {
        let request = self.0;
        core::mem::forget(self);
        request
    }
}

impl Drop for PendingRequest {
    fn drop(&mut self) {
        let _ = dispose(self.0);
    }
}

type TransformCallback = unsafe extern "C" fn(*mut c_void, mln_resource_kind, mln_buffer_view, u64);

/// A host's transform callback, which answers through a request handle.
fn host_transform(
    registration: Arc<Registration>,
    callback: TransformCallback,
) -> impl Fn(Kind, &str, FinishedCallback) + Send + Sync + 'static {
    move |kind, url, finished| {
        let object = Arc::new(TransformRequest(Mutex::new(Some(finished))));
        // A full table drops the request, which fails it.
        let Ok(request) = TRANSFORM_REQUESTS.insert(object) else { return };
        let pending = PendingRequest(request);
        let url = LentText::new(url);
        let kind = abi_kind(kind);
        registration.deliver(move |user_data| {
            let request = pending.hand_over();
            // SAFETY: the host's transform callback, with its user data, a
            // URL that outlives the call, and the request it owns.
            unsafe { callback(user_data.get(), kind, url.view(), request) };
        });
    }
}

/// `mln_runtime_set_resource_transform()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_runtime_set_resource_transform(
    runtime: mln_runtime,
    transform: *const mln_resource_transform,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        let object = runtime::resolve(runtime)?;
        if transform.is_null() {
            // SAFETY: the caller's contract.
            let pending = unsafe { PendingCompletion::optional(completion) }?;
            object.runtime.clear_resource_transform(runtime::command_reply(pending))?;
            return Ok(());
        }
        // SAFETY: the caller's contract.
        let transform = unsafe { abi::read_sized(transform) }?;
        let (callback, registration) = Registration::new(
            "transform",
            transform.callback,
            transform.user_data,
            transform.release_user_data,
            transform.queue,
        )?;
        let registration = Arc::new(registration);
        // SAFETY: the caller's contract.
        let pending = unsafe { PendingCompletion::optional(completion) }?;
        // As for a resource provider, the runtime owns the user data from
        // before the command goes out.
        let claim = registration.claim();
        let command = object.runtime.set_resource_transform(
            host_transform(Arc::clone(&registration), callback),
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

/// Ends `request` with `result`.
fn answer(request: mln_resource_transform_request, result: TransformResult) -> Result<(), Error> {
    let object = TRANSFORM_REQUESTS.remove(request)?;
    let finished = object.0.lock().take();
    let finished = finished.ok_or_else(|| Error::invalid_state("the resource transform request was answered"))?;
    finished(result);
    Ok(())
}

/// An HTTP header's name and value: a field name that neither the library
/// nor the platform manages, and a field value. A failure's message names
/// the header but never its value.
///
/// # Safety
///
/// As for [`buffer::bytes`] on both views.
unsafe fn http_header(name: mln_buffer_view, value: mln_buffer_view) -> Result<(String, String), Error> {
    // SAFETY: the caller's contract.
    let name = unsafe { buffer::bytes(name, "HTTP header name") }?;
    // SAFETY: the caller's contract.
    let value = unsafe { buffer::bytes(value, "HTTP header value") }?;
    let is_token = |byte: &u8| byte.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(byte);
    if name.is_empty() || !name.iter().all(is_token) {
        return Err(Error::invalid_argument("HTTP header name is not a valid field name"));
    }
    if !value.iter().all(|&byte| byte == b'\t' || (byte >= 0x20 && byte != 0x7F)) {
        return Err(Error::invalid_argument("HTTP header value contains a disallowed control byte"));
    }
    let value =
        core::str::from_utf8(value).map_err(|_| Error::invalid_argument("HTTP header value must be valid UTF-8"))?;
    // A field name is ASCII.
    let name = String::from_utf8_lossy(name).into_owned();
    if ::mln_runtime::is_managed_http_header(&name) {
        return Err(Error::invalid_argument(format!(
            "HTTP header \"{name}\" is managed by the library or the platform transport"
        )));
    }
    Ok((name, value.to_owned()))
}

/// The changes to a request that a host's answer describes: none for a null
/// one.
///
/// # Safety
///
/// `response` is null or points to a readable `mln_resource_transform_response`
/// of the `size` it declares, whose views and headers are valid.
unsafe fn host_response(response: *const mln_resource_transform_response) -> Result<Transformed, Error> {
    if response.is_null() {
        return Ok(Transformed::default());
    }
    // SAFETY: the caller's contract.
    let response = unsafe { abi::read_sized(response) }?;
    // SAFETY: the caller's contract.
    let url = unsafe { buffer::text(response.url, "url") }?;
    let headers = if response.header_count == 0 {
        &[]
    } else if response.headers.is_null() {
        return Err(Error::invalid_argument("headers must not be null with a nonzero header_count"));
    } else {
        // SAFETY: non-null, and the caller's contract.
        unsafe { core::slice::from_raw_parts(response.headers, response.header_count) }
    };
    let headers = headers
        .iter()
        .enumerate()
        .map(|(index, header)| {
            // SAFETY: the caller's contract.
            unsafe { http_header(header.name, header.value) }
                .map_err(|error| Error::invalid_argument(format!("header {index}: {}", error.message())))
        })
        .collect::<Result<_, _>>()?;
    Ok(Transformed { url: (!url.is_empty()).then(|| url.to_owned()), headers })
}

/// `mln_resource_transform_request_complete()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_resource_transform_request_complete(
    request: mln_resource_transform_request,
    response: *const mln_resource_transform_response,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    let status = export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let transformed = unsafe { host_response(response) }?;
        answer(request, Ok(transformed))
    });
    if status != MLN_STATUS_OK {
        let _ = dispose(request);
    }
    status
}

/// `mln_resource_transform_request_fail()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_resource_transform_request_fail(
    request: mln_resource_transform_request,
    error: *const mln_resource_transform_error,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    let status = export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let error = unsafe { abi::read_sized(error) }?;
        let fields = abi::Fields::new(
            error.fields,
            KNOWN_RESOURCE_TRANSFORM_ERROR_FIELDS,
            "mln_resource_transform_error.fields",
        )?;
        if !resources::is_error_reason(error.reason) {
            return Err(Error::invalid_argument(format!(
                "mln_resource_transform_error.reason {} is out of range",
                error.reason
            )));
        }
        // SAFETY: the caller's contract.
        let message = unsafe { buffer::text(error.message, "message") }?;
        let message = if message.is_empty() { "resource transform failed" } else { message };
        let retry_after = fields
            .get(MLN_RESOURCE_TRANSFORM_ERROR_RETRY_AFTER, error.retry_after_unix_ms)
            .map(|unix_ms| Timestamp::from_secs(unix_ms / 1000));
        answer(request, Err(resources::resource_error(error.reason, message.to_owned(), retry_after)))
    });
    if status != MLN_STATUS_OK {
        let _ = dispose(request);
    }
    status
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generated::types::{MLN_STATUS_INVALID_STATE, mln_http_header};

    fn view(text: &[u8]) -> mln_buffer_view {
        mln_buffer_view { data: text.as_ptr().cast(), size: text.len() }
    }

    #[test]
    fn headers_must_be_fields_the_library_does_not_manage() {
        // SAFETY: each view names a live slice.
        unsafe {
            assert_eq!(http_header(view(b"X-Token"), view(b"a b")).unwrap(), ("X-Token".into(), "a b".into()));
            let refused: [(&[u8], &[u8]); 6] = [
                (b"Bad Name", b"v"),
                (b"", b"v"),
                (b"X", b"bad\r\nvalue"),
                (b"range", b"bytes=0-1"),
                (b"X", b"\xff"),
                (b"X", b"a\0b"),
            ];
            for (name, value) in refused {
                let error = http_header(view(name), view(value)).unwrap_err();
                assert!(!error.message().contains("value\""), "{error}");
            }
            let null = mln_buffer_view { data: core::ptr::null(), size: 1 };
            assert!(http_header(null, view(b"v")).is_err());
        }
    }

    #[test]
    fn an_answer_names_a_refused_header_but_not_its_value() {
        let headers = [
            mln_http_header { name: view(b"X-Token"), value: view(b"token") },
            mln_http_header { name: view(b"Authorization"), value: view(b"secret\r\n") },
        ];
        let response = mln_resource_transform_response {
            size: size_of::<mln_resource_transform_response>() as u32,
            url: view(b""),
            headers: headers.as_ptr(),
            header_count: headers.len(),
        };
        // SAFETY: a local response whose views name live slices.
        let error = unsafe { host_response(&raw const response) }.unwrap_err();
        assert!(error.message().starts_with("header 1:"), "{error}");
        assert!(!error.message().contains("secret"), "{error}");
    }

    #[test]
    fn a_released_transform_request_fails_once() {
        let (sender, receiver) = std::sync::mpsc::channel();
        let finished: FinishedCallback = Box::new(move |result| sender.send(result).unwrap());
        let request = TRANSFORM_REQUESTS.insert(Arc::new(TransformRequest(Mutex::new(Some(finished))))).unwrap();
        crate::base::tests::dispose(request);
        let error = receiver.try_recv().unwrap().unwrap_err();
        assert!(error.message.contains("without an answer"), "{error}");
        // SAFETY: a local view and a null diagnostic.
        let again =
            unsafe { mln_resource_transform_request_complete(request, core::ptr::null(), core::ptr::null_mut()) };
        assert_eq!(again, MLN_STATUS_INVALID_STATE);
        assert!(receiver.try_recv().is_err());
    }
}
