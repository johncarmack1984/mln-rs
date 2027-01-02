//! The browser's `fetch`, which `OnlineCore` starts its transfers with.
//! The browser's HTTP cache does the caching. A host can hand it responses it
//! fetched ahead (`OnlineCore::set_fetch_preloads`).

use js_sys::{Array, Function, Uint8Array};
use wasm_bindgen::prelude::*;

use crate::storage::http_transport::{self, RawResponse, TransferRequest};
use crate::storage::response::{Reason, ResourceError};
use crate::web::{abort_fetch_js, settle_promise, start_fetch_js};

#[derive(Default)]
pub(crate) struct FetchTransport {
    /// Where the host's responses fetched ahead come from.
    preloads: Option<Function>,
}

/// Single-threaded `wasm32` cancel handle wrapping the JS `AbortController`.
struct CancelHandle(JsValue);

// SAFETY: wasm32-unknown-unknown without atomics has one thread, so the
// cancel handler always runs on the thread that created the controller.
#[expect(unsafe_code, reason = "wasm32-unknown-unknown has no threads")]
unsafe impl Send for CancelHandle {}

impl FetchTransport {
    /// Sets where the transport looks before it fetches a whole resource
    /// (one without a data range): `take(url)` returns a promise of the
    /// `Response` the host fetched ahead for exactly `url`, at most once for
    /// each, or undefined. A promise that rejects is fetched again, as if
    /// there had been none. Responses are used as they are, whatever their
    /// status, as a fetch of `url` would have answered.
    pub(crate) fn set_preloads(&mut self, take: Option<Function>) {
        self.preloads = take;
    }

    /// Starts the transfer of `request` on the browser's event loop, calling
    /// `request.finish` once settled, or aborting the fetch once the request
    /// is dropped.
    pub(crate) fn start(&self, request: TransferRequest) {
        if request.is_cancelled() {
            return;
        }
        let resource = request.resource();
        let extra = request.headers();
        let range = http_transport::range_header(resource);
        let accept = http_transport::accept_header(resource, extra);
        let extra_js = Array::new();
        for (name, value) in extra {
            extra_js.push(&JsValue::from_str(name));
            extra_js.push(&JsValue::from_str(value));
        }
        let revalidate = resource.prior.is_some();
        let has_range = resource.data_range.is_some();
        let started = start_fetch_js(
            &resource.url,
            range.as_deref(),
            accept,
            &extra_js,
            self.preloads.as_ref(),
            revalidate,
            has_range,
        );
        let controller = started.get(0);
        let promise: js_sys::Promise = started.get(1).unchecked_into();

        if !controller.is_null() && !controller.is_undefined() {
            let cancel = CancelHandle(controller);
            request.set_cancel_handler(move || {
                abort_fetch_js(&cancel.0);
            });
        }

        settle_promise(&promise, move |outcome| {
            if request.is_cancelled() {
                return;
            }
            request.finish(decode_fetch_result(outcome));
        });
    }
}

fn error_message(error: &JsValue) -> String {
    error.as_string().unwrap_or_else(|| format!("{error:?}"))
}

fn read_headers(val: &JsValue) -> Vec<(String, String)> {
    let Some(arr) = val.dyn_ref::<Array>() else {
        return Vec::new();
    };
    let len = arr.length();
    let mut headers = Vec::with_capacity((len / 2) as usize);
    let mut i = 0u32;
    while i + 1 < len {
        headers.push((arr.get(i).as_string().unwrap_or_default(), arr.get(i + 1).as_string().unwrap_or_default()));
        i += 2;
    }
    headers
}

fn decode_fetch_result(outcome: Result<JsValue, JsValue>) -> Result<RawResponse, Box<ResourceError>> {
    let result = outcome.map_err(|err| Box::new(ResourceError::new(Reason::Connection, error_message(&err))))?;
    let arr: Array = result.unchecked_into();
    let kind = arr.get(0).as_f64().unwrap_or(1.0) as u32;
    match kind {
        0 => {
            let status = arr.get(1).as_f64().unwrap_or(0.0) as i64;
            let stale = arr.get(2).as_bool().unwrap_or(false);
            let headers = read_headers(&arr.get(3));
            let body = arr
                .get(4)
                .dyn_into::<Uint8Array>()
                .map(|a| a.to_vec())
                .map_err(|_| Box::new(ResourceError::new(Reason::Connection, "missing response body".to_owned())));
            Ok(RawResponse { status, headers, body, stale })
        }
        2 => Err(Box::new(ResourceError::new(
            Reason::Other,
            "A request with the host's HTTP headers can't follow a redirect in the browser",
        ))),
        3 => Err(Box::new(http_transport::range_not_supported_error())),
        4 => {
            let status = arr.get(1).as_f64().unwrap_or(0.0) as i64;
            let stale = arr.get(2).as_bool().unwrap_or(false);
            let headers = read_headers(&arr.get(3));
            let err = arr.get(4);
            Ok(RawResponse {
                status,
                headers,
                body: Err(Box::new(ResourceError::new(Reason::Connection, error_message(&err)))),
                stale,
            })
        }
        _ => {
            let err = arr.get(4);
            Err(Box::new(ResourceError::new(Reason::Connection, error_message(&err))))
        }
    }
}
