//! Android HTTP transport built on `android.net.http.HttpEngine` (`UrlRequest`)
//! when available (Android 14+, or Android 12–13 with SDK extension S ≥ 7 once
//! [`init`](crate::storage::android::init) retains an application `Context`
//! that holds `ACCESS_NETWORK_STATE`), falling back lazily to
//! [`http_url_connection_transport::Transport`] otherwise.
//!
//! `HttpEngine` runs asynchronous transfers over Chromium's network stack with
//! Happy Eyeballs, HTTP/2, QUIC, and Android's TLS trust store, proxy settings,
//! and network security configuration, without spawning blocking worker threads.
//! Callbacks arrive via the prebuilt `android_http/url_request_bridge.dex`
//! (`UrlRequestBridge.java`, regenerated with
//! `mise -E target-android run generate:android-http-dex`) loaded through
//! `InMemoryDexClassLoader` and bound with JNI `RegisterNatives`.
//!
//! Request headers match the other transports (`Range` + `Accept-Encoding:
//! identity`, `If-None-Match` or `If-Modified-Since`, `Accept`, `User-Agent`,
//! plus the host's `TransferRequest::headers`). Same-origin redirects (and
//! redirects without host headers) call `UrlRequest.followRedirect()`;
//! cross-origin redirects with host headers cancel the active request and start
//! a fresh one without the host's headers (restoring the default `User-Agent`).
//! A `200 OK` to a ranged request is cancelled in `onResponseStarted` before
//! any body bytes transfer, and non-200/206 responses cancel immediately after
//! headers so no unread request stays live.

#![expect(unsafe_code, reason = "JNI, RegisterNatives, and direct ByteBuffer access are the FFI here")]

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use jni::errors::Error as JniError;
use jni::objects::{Global, JByteBuffer, JClass, JObject, JString, JValue, JValueOwned};
use jni::sys::{JNIEnv, jobject};
use jni::{Env, EnvUnowned, NativeMethod, jni_sig, jni_str};
use parking_lot::{Condvar, Mutex};

use crate::exec::panic;
use crate::log_target;
use crate::storage::http_transport::{
    HttpTransport, RawResponse, TransferRequest, build_request_headers, range_ignored, range_not_supported_error,
    same_origin,
};
use crate::storage::http_url_connection_transport;
use crate::storage::redirect::has_http_scheme;
use crate::storage::response::{Reason, ResourceError};

const BRIDGE_CLASS_NAME: &str = "org.maplibre.mln.UrlRequestBridge";
const BRIDGE_DEX: &[u8] = include_bytes!("android_http/url_request_bridge.dex");

/// How long a transfer may go without progress (connect, redirect, response
/// headers, or a body chunk) before it fails with `Reason::Connection`,
/// matching the `NSURLSession` transport's idle timeout.
const IDLE_TIMEOUT: Duration = Duration::from_secs(30);

/// Matches ureq's and `HttpURLConnection`'s redirect limit.
const MAXIMUM_REDIRECTS: u32 = 10;

/// Direct `ByteBuffer` chunk size for `UrlRequest.read()`.
const BUFFER_SIZE: i32 = 64 * 1024;

/// Cap pre-allocation from untrusted `Content-Length` headers.
const MAX_INITIAL_CAPACITY: usize = 16 * 1024 * 1024;

/// The permission that `HttpEngine`'s network stack needs. Without it, building
/// an engine throws on `HttpEngine`'s own thread, which kills the process
/// before mln-rs can fall back.
const ACCESS_NETWORK_STATE: &str = "android.permission.ACCESS_NETWORK_STATE";

/// `android.content.pm.PackageManager.PERMISSION_GRANTED`.
const PERMISSION_GRANTED: i32 = 0;

/// `android.net.http.NetworkException.ERROR_OTHER`.
const NETWORK_EXCEPTION_ERROR_OTHER: i32 = 11;

/// Process-wide `HttpEngine`, callback `Executor`, and registered
/// `UrlRequestBridge` class, initialized once an application `Context` is
/// retained.
struct SharedEngine {
    engine: Global<JObject<'static>>,
    executor: Global<JObject<'static>>,
    bridge_class: Global<JClass<'static>>,
}

static SHARED_ENGINE: OnceLock<Option<SharedEngine>> = OnceLock::new();
static NEXT_REQUEST_ID: AtomicU64 = AtomicU64::new(1);
static ACTIVE: Mutex<BTreeMap<u64, ActiveRequest>> = Mutex::new(BTreeMap::new());
static WATCHDOG_WAKE: Condvar = Condvar::new();

struct ActiveRequest {
    idle_timeout: Duration,
    deadline: Instant,
    request: TransferRequest,
    user_agent: Arc<str>,
    headers: Vec<(String, String)>,
    redirects: u32,
    url_request: Arc<Global<JObject<'static>>>,
    status: i64,
    response_headers: Vec<(String, String)>,
    body: Vec<u8>,
}

/// Android `HttpTransport`: uses async `android.net.http.HttpEngine` when
/// available, or delegates to [`http_url_connection_transport::Transport`].
///
/// Dropping the transport lets in-flight transfers finish (matching
/// `NSURLSessionTransport`); dropping an individual `Request` cancels it.
pub(crate) struct Transport {
    user_agent: Arc<str>,
    idle_timeout: Duration,
    fallback: OnceLock<http_url_connection_transport::Transport>,
}

impl Transport {
    pub(crate) fn new(user_agent: &Arc<str>) -> Self {
        Self::with_idle_timeout(user_agent, IDLE_TIMEOUT)
    }

    fn with_idle_timeout(user_agent: &Arc<str>, idle_timeout: Duration) -> Self {
        Self { user_agent: Arc::clone(user_agent), idle_timeout, fallback: OnceLock::new() }
    }

    fn fallback(&self) -> &http_url_connection_transport::Transport {
        self.fallback.get_or_init(|| http_url_connection_transport::Transport::new(&self.user_agent))
    }
}

impl HttpTransport for Transport {
    fn start(&self, request: TransferRequest) {
        if request.is_cancelled() {
            return;
        }
        let Some(vm) = mln_style::android::java_vm() else {
            request
                .finish(Err(Box::new(ResourceError::new(Reason::Other, "HTTP requests need Android initialization"))));
            return;
        };
        let mut request = Some(request);
        let _ = vm.attach_current_thread(|env| -> Result<(), JniError> {
            let Some(engine) = shared_engine(env) else {
                return Ok(());
            };
            let Some(request) = request.take() else {
                return Ok(());
            };
            let url = request.resource().url.clone();
            let headers = request.headers().to_vec();
            launch_request(env, engine, request, &url, headers, &self.user_agent, self.idle_timeout, 0);
            Ok(())
        });
        if let Some(request) = request {
            self.fallback().start(request);
        }
    }
}

/// Builds and starts a `UrlRequest`, finishing `request` with an error
/// immediately if the URL scheme is unsupported or JNI setup fails.
#[expect(clippy::too_many_arguments, reason = "internal launch parameters for initial and redirected requests")]
fn launch_request(
    env: &mut Env<'_>,
    engine: &SharedEngine,
    request: TransferRequest,
    url: &str,
    headers: Vec<(String, String)>,
    user_agent: &Arc<str>,
    idle_timeout: Duration,
    redirects: u32,
) {
    if request.is_cancelled() {
        return;
    }
    if !has_http_scheme(url) {
        request.finish(Err(Box::new(ResourceError::new(Reason::Other, format!("Unsupported URL {url}")))));
        return;
    }

    let id = NEXT_REQUEST_ID.fetch_add(1, Ordering::Relaxed);
    let url_request = match build_url_request(env, engine, id, &request, url, &headers, user_agent) {
        Ok(req) => Arc::new(req),
        Err(error) => {
            let err = failure(env, &error);
            request.finish(Err(Box::new(err)));
            return;
        }
    };

    let cancel_handle = Arc::clone(&url_request);
    request.set_cancel_handler(move || cancel_url_request(&cancel_handle));
    if request.is_cancelled() {
        return;
    }

    ACTIVE.lock().insert(
        id,
        ActiveRequest {
            idle_timeout,
            deadline: Instant::now() + idle_timeout,
            request,
            user_agent: Arc::clone(user_agent),
            headers,
            redirects,
            url_request: Arc::clone(&url_request),
            status: 0,
            response_headers: Vec::new(),
            body: Vec::new(),
        },
    );
    WATCHDOG_WAKE.notify_one();

    if let Err(error) = env.call_method(url_request.as_obj(), jni_str!("start"), jni_sig!("()V"), &[]) {
        let err = failure(env, &error);
        let removed = ACTIVE.lock().remove(&id);
        if let Some(active) = removed {
            active.request.finish(Err(Box::new(err)));
        }
        return;
    }

    // `UrlRequest.cancel()` has no effect before `start()`. If cancellation or
    // watchdog expiry arrived before or during `start()`, cancel now (calling
    // `cancel()` on an already-finished request is a no-op).
    if ACTIVE.lock().get(&id).is_none_or(|entry| entry.request.is_cancelled()) {
        cancel_local(env, url_request.as_obj());
    }
}

fn build_url_request(
    env: &mut Env<'_>,
    engine: &SharedEngine,
    id: u64,
    request: &TransferRequest,
    url: &str,
    headers: &[(String, String)],
    user_agent: &str,
) -> Result<Global<JObject<'static>>, JniError> {
    let url = env.new_string(url)?;
    let callback = env.new_object(&*engine.bridge_class, jni_sig!("(J)V"), &[JValue::Long(id as i64)])?;
    let builder = env
        .call_method(
            engine.engine.as_obj(),
            jni_str!("newUrlRequestBuilder"),
            jni_sig!(
                "(Ljava/lang/String;Ljava/util/concurrent/Executor;Landroid/net/http/UrlRequest$Callback;)Landroid/net/http/UrlRequest$Builder;"
            ),
            &[
                JValue::Object(&url.into()),
                JValue::Object(engine.executor.as_obj()),
                JValue::Object(&callback),
            ],
        )?
        .l()?;
    let method = env.new_string("GET")?;
    let _ = env.call_method(
        &builder,
        jni_str!("setHttpMethod"),
        jni_sig!("(Ljava/lang/String;)Landroid/net/http/UrlRequest$Builder;"),
        &[JValue::Object(&method.into())],
    )?;
    let _ = env.call_method(
        &builder,
        jni_str!("setCacheDisabled"),
        jni_sig!("(Z)Landroid/net/http/UrlRequest$Builder;"),
        &[JValue::Bool(true)],
    )?;

    let mut add_header = |name: &str, value: &str| -> Result<(), JniError> {
        let (name, value) = (env.new_string(name)?, env.new_string(value)?);
        let _ = env.call_method(
            &builder,
            jni_str!("addHeader"),
            jni_sig!("(Ljava/lang/String;Ljava/lang/String;)Landroid/net/http/UrlRequest$Builder;"),
            &[JValue::from(&name), JValue::from(&value)],
        )?;
        env.delete_local_ref(name);
        env.delete_local_ref(value);
        Ok(())
    };
    for (name, value) in build_request_headers(request.resource(), headers, Some(user_agent)) {
        add_header(&name, &value)?;
    }

    let request =
        env.call_method(&builder, jni_str!("build"), jni_sig!("()Landroid/net/http/UrlRequest;"), &[])?.l()?;
    env.new_global_ref(&request)
}

fn take_overdue(entries: &mut BTreeMap<u64, ActiveRequest>, now: Instant) -> (Vec<ActiveRequest>, Option<Instant>) {
    let mut expired_ids = Vec::new();
    let mut next_deadline: Option<Instant> = None;
    for (&id, entry) in entries.iter() {
        if entry.deadline <= now {
            expired_ids.push(id);
        } else {
            next_deadline = Some(next_deadline.map_or(entry.deadline, |d| d.min(entry.deadline)));
        }
    }
    let expired = expired_ids.into_iter().filter_map(|id| entries.remove(&id)).collect();
    (expired, next_deadline)
}

fn finish_expired(expired: Vec<ActiveRequest>) {
    for entry in expired {
        cancel_url_request(&entry.url_request);
        entry.request.finish(Err(Box::new(ResourceError::new(Reason::Connection, "HTTP request timed out"))));
    }
}

fn watchdog_loop() {
    let mut active = ACTIVE.lock();
    loop {
        let (expired, next_deadline) = take_overdue(&mut active, Instant::now());
        if !expired.is_empty() {
            drop(active);
            finish_expired(expired);
            active = ACTIVE.lock();
            continue;
        }
        match next_deadline {
            Some(deadline) => {
                WATCHDOG_WAKE.wait_until(&mut active, deadline);
            }
            None => WATCHDOG_WAKE.wait(&mut active),
        }
    }
}

fn cancel_url_request(url_request: &Global<JObject<'static>>) {
    let Some(vm) = mln_style::android::java_vm() else { return };
    let _ = vm.attach_current_thread(|env| -> Result<(), JniError> {
        cancel_local(env, url_request.as_obj());
        Ok(())
    });
}

fn cancel_local(env: &mut Env<'_>, url_request: &JObject<'_>) {
    if env.call_method(url_request, jni_str!("cancel"), jni_sig!("()V"), &[]).is_err() {
        env.exception_clear();
    }
}

/// Returns the shared `HttpEngine` once `android::init` has retained an
/// application `Context` that holds `ACCESS_NETWORK_STATE` and the platform
/// provides `android.net.http.HttpEngine`.
fn shared_engine(env: &mut Env<'_>) -> Option<&'static SharedEngine> {
    let context = crate::storage::android::application_context()?;
    SHARED_ENGINE
        .get_or_init(|| match init_shared_engine(env, context.as_obj()) {
            Ok(engine) => engine,
            Err(error) => {
                if env.exception_check() {
                    env.exception_clear();
                }
                tracing::warn!(
                    target: log_target::GENERAL,
                    error = %error,
                    "Could not initialize Android HttpEngine; falling back to HttpURLConnection"
                );
                None
            }
        })
        .as_ref()
}

fn init_shared_engine(env: &mut Env<'_>, context: &JObject<'_>) -> Result<Option<SharedEngine>, JniError> {
    let Ok(builder_class) = env.find_class(jni_str!("android/net/http/HttpEngine$Builder")) else {
        if env.exception_check() {
            env.exception_clear();
        }
        return Ok(None);
    };
    if !holds_permission(env, context, ACCESS_NETWORK_STATE)? {
        tracing::info!(
            target: log_target::GENERAL,
            permission = ACCESS_NETWORK_STATE,
            "App lacks the permission that Android HttpEngine needs; using HttpURLConnection"
        );
        return Ok(None);
    }
    let builder =
        env.new_object(builder_class, jni_sig!("(Landroid/content/Context;)V"), &[JValue::Object(context)])?;
    let engine = env.call_method(&builder, jni_str!("build"), jni_sig!("()Landroid/net/http/HttpEngine;"), &[])?.l()?;
    if engine.is_null() {
        return Ok(None);
    }

    let parent_loader =
        env.call_method(context, jni_str!("getClassLoader"), jni_sig!("()Ljava/lang/ClassLoader;"), &[])?.l()?;
    let parent_loader = if parent_loader.is_null() {
        env.call_static_method(
            jni_str!("java/lang/ClassLoader"),
            jni_str!("getSystemClassLoader"),
            jni_sig!("()Ljava/lang/ClassLoader;"),
            &[],
        )?
        .l()?
    } else {
        parent_loader
    };
    let bridge_class = load_and_register_bridge(env, &parent_loader)?;
    let executor = env
        .call_static_method(
            jni_str!("java/util/concurrent/Executors"),
            jni_str!("newSingleThreadExecutor"),
            jni_sig!("()Ljava/util/concurrent/ExecutorService;"),
            &[],
        )?
        .l()?;

    if crate::exec::thread::spawn("HTTPFileSource timeout", watchdog_loop).is_err() {
        tracing::warn!(
            target: log_target::GENERAL,
            "Could not spawn Android HttpEngine timeout thread; falling back to HttpURLConnection"
        );
        return Ok(None);
    }

    Ok(Some(SharedEngine {
        engine: env.new_global_ref(&engine)?,
        executor: env.new_global_ref(&executor)?,
        bridge_class,
    }))
}

fn holds_permission(env: &mut Env<'_>, context: &JObject<'_>, permission: &str) -> Result<bool, JniError> {
    let permission = env.new_string(permission)?;
    let status = env
        .call_method(
            context,
            jni_str!("checkSelfPermission"),
            jni_sig!("(Ljava/lang/String;)I"),
            &[JValue::Object(&permission)],
        )?
        .i()?;
    Ok(status == PERMISSION_GRANTED)
}

fn load_and_register_bridge(
    env: &mut Env<'_>,
    parent_loader: &JObject<'_>,
) -> Result<Global<JClass<'static>>, JniError> {
    let jbytes = env.byte_array_from_slice(BRIDGE_DEX)?;
    let byte_buffer = env
        .call_static_method(
            jni_str!("java/nio/ByteBuffer"),
            jni_str!("wrap"),
            jni_sig!("([B)Ljava/nio/ByteBuffer;"),
            &[JValue::Object(&jbytes.into())],
        )?
        .l()?;
    let loader = env.new_object(
        jni_str!("dalvik/system/InMemoryDexClassLoader"),
        jni_sig!("(Ljava/nio/ByteBuffer;Ljava/lang/ClassLoader;)V"),
        &[JValue::Object(&byte_buffer), JValue::Object(parent_loader)],
    )?;
    let class_name = env.new_string(BRIDGE_CLASS_NAME)?;
    let loaded = env
        .call_method(
            &loader,
            jni_str!("loadClass"),
            jni_sig!("(Ljava/lang/String;)Ljava/lang/Class;"),
            &[JValue::Object(&class_name.into())],
        )?
        .l()?;
    let class = env.cast_local::<JClass<'_>>(loaded)?;
    // SAFETY: method names, signatures, and pointers match `UrlRequestBridge.java`.
    let methods = unsafe {
        [
            NativeMethod::from_raw_parts(
                jni_str!("onRedirectReceived"),
                jni_str!("(Landroid/net/http/UrlRequest;Landroid/net/http/UrlResponseInfo;Ljava/lang/String;)V"),
                native_on_redirect_received as *mut c_void,
            ),
            NativeMethod::from_raw_parts(
                jni_str!("onResponseStarted"),
                jni_str!("(Landroid/net/http/UrlRequest;Landroid/net/http/UrlResponseInfo;)V"),
                native_on_response_started as *mut c_void,
            ),
            NativeMethod::from_raw_parts(
                jni_str!("onReadCompleted"),
                jni_str!("(Landroid/net/http/UrlRequest;Landroid/net/http/UrlResponseInfo;Ljava/nio/ByteBuffer;)V"),
                native_on_read_completed as *mut c_void,
            ),
            NativeMethod::from_raw_parts(
                jni_str!("onSucceeded"),
                jni_str!("(Landroid/net/http/UrlRequest;Landroid/net/http/UrlResponseInfo;)V"),
                native_on_succeeded as *mut c_void,
            ),
            NativeMethod::from_raw_parts(
                jni_str!("onFailed"),
                jni_str!(
                    "(Landroid/net/http/UrlRequest;Landroid/net/http/UrlResponseInfo;Landroid/net/http/HttpException;)V"
                ),
                native_on_failed as *mut c_void,
            ),
            NativeMethod::from_raw_parts(
                jni_str!("onCanceled"),
                jni_str!("(Landroid/net/http/UrlRequest;Landroid/net/http/UrlResponseInfo;)V"),
                native_on_canceled as *mut c_void,
            ),
        ]
    };
    // SAFETY: `methods` are bound to `UrlRequestBridge` loaded from `BRIDGE_DEX`.
    unsafe { env.register_native_methods(&class, &methods) }?;
    env.new_global_ref(class)
}

// ---------------------------------------------------------------------------
// JNI callback entry points (bound via RegisterNatives to UrlRequestBridge)
// ---------------------------------------------------------------------------

fn jni_callback(raw_env: *mut JNIEnv, f: impl FnOnce(&mut Env<'_>) + std::panic::UnwindSafe) {
    let _ = panic::catch(|| {
        // SAFETY: `raw_env` is the calling thread's `JNIEnv*` from ART.
        let mut env = unsafe { EnvUnowned::from_raw(raw_env) };
        let _ = env.with_env(|env| -> Result<(), JniError> {
            f(env);
            Ok(())
        });
    });
}

unsafe extern "system" fn native_on_redirect_received(
    raw_env: *mut JNIEnv,
    raw_this: jobject,
    raw_request: jobject,
    raw_info: jobject,
    raw_new_location: jobject,
) {
    jni_callback(raw_env, |env| {
        // SAFETY: live JNI arguments from ART.
        let (this, request, info, location) = unsafe {
            (
                JObject::from_raw(env, raw_this),
                JObject::from_raw(env, raw_request),
                JObject::from_raw(env, raw_info),
                JObject::from_raw(env, raw_new_location),
            )
        };
        handle_redirect(env, &this, &request, &info, &location);
    });
}

unsafe extern "system" fn native_on_response_started(
    raw_env: *mut JNIEnv,
    raw_this: jobject,
    raw_request: jobject,
    raw_info: jobject,
) {
    jni_callback(raw_env, |env| {
        // SAFETY: live JNI arguments from ART.
        let (this, request, info) = unsafe {
            (JObject::from_raw(env, raw_this), JObject::from_raw(env, raw_request), JObject::from_raw(env, raw_info))
        };
        handle_response_started(env, &this, &request, &info);
    });
}

unsafe extern "system" fn native_on_read_completed(
    raw_env: *mut JNIEnv,
    raw_this: jobject,
    raw_request: jobject,
    _raw_info: jobject,
    raw_buffer: jobject,
) {
    jni_callback(raw_env, |env| {
        // SAFETY: live JNI arguments from ART.
        let (this, request, buffer) = unsafe {
            (JObject::from_raw(env, raw_this), JObject::from_raw(env, raw_request), JObject::from_raw(env, raw_buffer))
        };
        handle_read_completed(env, &this, &request, &buffer);
    });
}

unsafe extern "system" fn native_on_succeeded(
    raw_env: *mut JNIEnv,
    raw_this: jobject,
    _raw_request: jobject,
    _raw_info: jobject,
) {
    jni_callback(raw_env, |env| {
        // SAFETY: live JNI argument from ART.
        let this = unsafe { JObject::from_raw(env, raw_this) };
        handle_succeeded(env, &this);
    });
}

unsafe extern "system" fn native_on_failed(
    raw_env: *mut JNIEnv,
    raw_this: jobject,
    _raw_request: jobject,
    _raw_info: jobject,
    raw_error: jobject,
) {
    jni_callback(raw_env, |env| {
        // SAFETY: live JNI arguments from ART.
        let (this, error) = unsafe { (JObject::from_raw(env, raw_this), JObject::from_raw(env, raw_error)) };
        handle_failed(env, &this, &error);
    });
}

unsafe extern "system" fn native_on_canceled(
    raw_env: *mut JNIEnv,
    raw_this: jobject,
    _raw_request: jobject,
    _raw_info: jobject,
) {
    jni_callback(raw_env, |env| {
        // SAFETY: live JNI argument from ART.
        let this = unsafe { JObject::from_raw(env, raw_this) };
        handle_canceled(env, &this);
    });
}

fn bridge_id(env: &mut Env<'_>, this: &JObject<'_>) -> Option<u64> {
    let id = env.get_field(this, jni_str!("id"), jni_sig!("J")).and_then(JValueOwned::j);
    if env.exception_check() {
        env.exception_clear();
    }
    id.ok().map(|id| id as u64)
}

/// Whether `current` and `next` can be proven same-origin without risking
/// authority-delimiter disagreement with Chromium (rejecting backslashes,
/// ASCII whitespace, and control characters so callers fail closed and strip
/// host headers whenever origin equality cannot be established).
fn safe_same_origin(current: Option<&str>, next: &str) -> bool {
    let is_clean = |url: &str| -> bool {
        let Some((_, rest)) = url.split_once("://") else {
            return false;
        };
        let authority = &rest[..rest.find(['/', '?', '#']).unwrap_or(rest.len())];
        !url.bytes().any(|b| b <= 0x20 || b == 0x7F) && !authority.contains('\\')
    };
    current.is_some_and(|cur| is_clean(cur) && is_clean(next) && same_origin(cur, next))
}

fn handle_redirect(
    env: &mut Env<'_>,
    this: &JObject<'_>,
    request: &JObject<'_>,
    info: &JObject<'_>,
    location: &JObject<'_>,
) {
    enum Action {
        Follow,
        Restart(Box<ActiveRequest>, String),
        Reject(Box<ActiveRequest>, ResourceError),
        Cancel(Option<Box<ActiveRequest>>),
    }

    let Some(id) = bridge_id(env, this) else {
        cancel_local(env, request);
        return;
    };
    let next = string(env, location);
    if env.exception_check() {
        env.exception_clear();
    }
    let Some(next) = next.ok().flatten() else {
        reject_and_cancel(env, id, request, ResourceError::new(Reason::Other, "Invalid redirect URL"));
        return;
    };
    if !has_http_scheme(&next) {
        reject_and_cancel(env, id, request, ResourceError::new(Reason::Other, format!("Unsupported URL {next}")));
        return;
    }
    let current_url = response_url(env, info);

    let action = {
        let mut active = ACTIVE.lock();
        let Some(entry) = active.get_mut(&id) else {
            return;
        };
        if entry.request.is_cancelled() {
            Action::Cancel(active.remove(&id).map(Box::new))
        } else if entry.redirects >= MAXIMUM_REDIRECTS {
            let Some(entry) = active.remove(&id) else {
                return;
            };
            Action::Reject(Box::new(entry), ResourceError::new(Reason::Other, "Too many redirects"))
        } else {
            entry.redirects += 1;
            if entry.headers.is_empty() || safe_same_origin(current_url.as_deref(), &next) {
                entry.deadline = Instant::now() + entry.idle_timeout;
                Action::Follow
            } else if let Some(entry) = active.remove(&id) {
                Action::Restart(Box::new(entry), next)
            } else {
                return;
            }
        }
    };

    match action {
        Action::Follow => {
            if let Err(error) = env.call_method(request, jni_str!("followRedirect"), jni_sig!("()V"), &[]) {
                let err = failure(env, &error);
                reject_and_cancel(env, id, request, err);
            }
        }
        Action::Restart(entry, next) => {
            cancel_local(env, request);
            if let Some(engine) = shared_engine(env) {
                launch_request(
                    env,
                    engine,
                    entry.request,
                    &next,
                    Vec::new(),
                    &entry.user_agent,
                    entry.idle_timeout,
                    entry.redirects,
                );
            } else {
                entry.request.finish(Err(Box::new(ResourceError::new(Reason::Other, "HttpEngine unavailable"))));
            }
        }
        Action::Reject(entry, err) => {
            cancel_local(env, request);
            entry.request.finish(Err(Box::new(err)));
        }
        Action::Cancel(entry) => {
            cancel_local(env, request);
            drop(entry);
        }
    }
}

fn handle_response_started(env: &mut Env<'_>, this: &JObject<'_>, request: &JObject<'_>, info: &JObject<'_>) {
    enum Action {
        Read,
        FinishUnread(Box<ActiveRequest>, i64, Vec<(String, String)>),
        Reject(Box<ActiveRequest>, ResourceError),
        Cancel(Option<Box<ActiveRequest>>),
    }

    let Some(id) = bridge_id(env, this) else {
        cancel_local(env, request);
        return;
    };
    let parsed = (|| -> Result<(i64, Vec<(String, String)>), JniError> {
        let status = env.call_method(info, jni_str!("getHttpStatusCode"), jni_sig!("()I"), &[])?.i()?;
        let headers = response_headers(env, info)?;
        Ok((i64::from(status), headers))
    })();
    let (status, headers) = match parsed {
        Ok(parsed) => parsed,
        Err(error) => {
            let err = failure(env, &error);
            reject_and_cancel(env, id, request, err);
            return;
        }
    };

    let action = {
        let mut active = ACTIVE.lock();
        let Some(entry) = active.get_mut(&id) else {
            return;
        };
        if entry.request.is_cancelled() {
            Action::Cancel(active.remove(&id).map(Box::new))
        } else if range_ignored(entry.request.resource(), status) {
            let Some(entry) = active.remove(&id) else {
                return;
            };
            Action::Reject(Box::new(entry), range_not_supported_error())
        } else if status == 200 || status == 206 {
            let content_length = headers
                .iter()
                .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
                .and_then(|(_, value)| value.trim().parse::<usize>().ok())
                .unwrap_or(0)
                .min(MAX_INITIAL_CAPACITY);
            entry.body = Vec::with_capacity(content_length);
            entry.status = status;
            entry.response_headers = headers;
            entry.deadline = Instant::now() + entry.idle_timeout;
            Action::Read
        } else {
            let Some(entry) = active.remove(&id) else {
                return;
            };
            Action::FinishUnread(Box::new(entry), status, headers)
        }
    };

    match action {
        Action::Read => {
            let read_result = env
                .call_static_method(
                    jni_str!("java/nio/ByteBuffer"),
                    jni_str!("allocateDirect"),
                    jni_sig!("(I)Ljava/nio/ByteBuffer;"),
                    &[JValue::Int(BUFFER_SIZE)],
                )
                .and_then(JValueOwned::l)
                .and_then(|buffer| {
                    env.call_method(
                        request,
                        jni_str!("read"),
                        jni_sig!("(Ljava/nio/ByteBuffer;)V"),
                        &[JValue::Object(&buffer)],
                    )
                });
            if let Err(error) = read_result {
                let err = failure(env, &error);
                reject_and_cancel(env, id, request, err);
            }
        }
        Action::FinishUnread(entry, status, headers) => {
            cancel_local(env, request);
            entry.request.finish(Ok(RawResponse { status, headers, body: Ok(Vec::new()), stale: false }));
        }
        Action::Reject(entry, err) => {
            cancel_local(env, request);
            entry.request.finish(Err(Box::new(err)));
        }
        Action::Cancel(entry) => {
            cancel_local(env, request);
            drop(entry);
        }
    }
}

fn handle_read_completed(env: &mut Env<'_>, this: &JObject<'_>, request: &JObject<'_>, buffer: &JObject<'_>) {
    let Some(id) = bridge_id(env, this) else {
        cancel_local(env, request);
        return;
    };
    let chunk_info = (|| -> Result<(*mut u8, usize), JniError> {
        let _ = env.call_method(buffer, jni_str!("flip"), jni_sig!("()Ljava/nio/Buffer;"), &[])?;
        let limit = env.call_method(buffer, jni_str!("limit"), jni_sig!("()I"), &[])?.i()?;
        let count = usize::try_from(limit).unwrap_or(0);
        if count == 0 {
            return Ok((std::ptr::null_mut(), 0));
        }
        let local = env.new_local_ref(buffer)?;
        let jbuf = env.cast_local::<JByteBuffer<'_>>(local)?;
        let ptr = env.get_direct_buffer_address(&jbuf)?;
        let cap = env.get_direct_buffer_capacity(&jbuf)?;
        Ok((ptr, count.min(cap)))
    })();
    let (ptr, len) = match chunk_info {
        Ok(info) => info,
        Err(error) => {
            let err = failure(env, &error);
            reject_and_cancel(env, id, request, err);
            return;
        }
    };

    let (still_active, cancelled_entry) = {
        let mut active = ACTIVE.lock();
        if let Some(entry) = active.get_mut(&id) {
            if entry.request.is_cancelled() {
                (false, active.remove(&id))
            } else {
                if len > 0 && !ptr.is_null() {
                    // SAFETY: `buffer` is a live direct `ByteBuffer` exclusively owned
                    // by this callback until the next `request.read()`, with capacity >= `len`.
                    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
                    entry.body.extend_from_slice(slice);
                }
                entry.deadline = Instant::now() + entry.idle_timeout;
                (true, None)
            }
        } else {
            (false, None)
        }
    };
    if !still_active {
        cancel_local(env, request);
        drop(cancelled_entry);
        return;
    }

    if let Err(error) =
        env.call_method(buffer, jni_str!("clear"), jni_sig!("()Ljava/nio/Buffer;"), &[]).and_then(|_| {
            env.call_method(request, jni_str!("read"), jni_sig!("(Ljava/nio/ByteBuffer;)V"), &[JValue::Object(buffer)])
        })
    {
        let err = failure(env, &error);
        reject_and_cancel(env, id, request, err);
    }
}

fn handle_succeeded(env: &mut Env<'_>, this: &JObject<'_>) {
    let Some(id) = bridge_id(env, this) else { return };
    let Some(entry) = ACTIVE.lock().remove(&id) else { return };
    entry.request.finish(Ok(RawResponse {
        status: entry.status,
        headers: entry.response_headers,
        body: Ok(entry.body),
        stale: false,
    }));
}

fn handle_failed(env: &mut Env<'_>, this: &JObject<'_>, error: &JObject<'_>) {
    let Some(id) = bridge_id(env, this) else { return };
    let Some(entry) = ACTIVE.lock().remove(&id) else { return };
    let err = if error.is_null() {
        Box::new(ResourceError::new(Reason::Other, "Error processing the request"))
    } else {
        let msg = exception_message(env, error);
        let reason = http_exception_reason(env, error, msg.as_deref());
        let msg = msg.unwrap_or_else(|| "Error processing the request".to_owned());
        Box::new(ResourceError::new(reason, msg))
    };
    entry.request.finish(Err(err));
}

fn handle_canceled(env: &mut Env<'_>, this: &JObject<'_>) {
    let Some(id) = bridge_id(env, this) else { return };
    let Some(entry) = ACTIVE.lock().remove(&id) else { return };
    entry.request.finish(Err(Box::new(ResourceError::new(Reason::Other, "Cancelled"))));
}

fn reject_and_cancel(env: &mut Env<'_>, id: u64, request: &JObject<'_>, error: ResourceError) {
    let removed = ACTIVE.lock().remove(&id);
    cancel_local(env, request);
    if let Some(entry) = removed {
        entry.request.finish(Err(Box::new(error)));
    }
}

// ---------------------------------------------------------------------------
// JNI helpers
// ---------------------------------------------------------------------------

fn response_url(env: &mut Env<'_>, info: &JObject<'_>) -> Option<String> {
    if info.is_null() {
        return None;
    }
    let url = env
        .call_method(info, jni_str!("getUrl"), jni_sig!("()Ljava/lang/String;"), &[])
        .and_then(JValueOwned::l)
        .and_then(|obj| string(env, &obj));
    if env.exception_check() {
        env.exception_clear();
    }
    url.ok().flatten()
}

fn response_headers(env: &mut Env<'_>, info: &JObject<'_>) -> Result<Vec<(String, String)>, JniError> {
    let block =
        env.call_method(info, jni_str!("getHeaders"), jni_sig!("()Landroid/net/http/HeaderBlock;"), &[])?.l()?;
    let list = env.call_method(&block, jni_str!("getAsList"), jni_sig!("()Ljava/util/List;"), &[])?.l()?;
    let len = env.call_method(&list, jni_str!("size"), jni_sig!("()I"), &[])?.i()?;
    let mut headers = Vec::with_capacity(usize::try_from(len).unwrap_or(0));
    for i in 0..len {
        let pair = env.with_local_frame(6, |env| -> Result<_, JniError> {
            let entry =
                env.call_method(&list, jni_str!("get"), jni_sig!("(I)Ljava/lang/Object;"), &[JValue::Int(i)])?.l()?;
            let key = env.call_method(&entry, jni_str!("getKey"), jni_sig!("()Ljava/lang/Object;"), &[])?.l()?;
            let val = env.call_method(&entry, jni_str!("getValue"), jni_sig!("()Ljava/lang/Object;"), &[])?.l()?;
            Ok((string(env, &key)?, string(env, &val)?))
        })?;
        if let (Some(name), Some(value)) = pair {
            headers.push((name, value));
        }
    }
    Ok(headers)
}

fn string(env: &mut Env<'_>, obj: &JObject<'_>) -> Result<Option<String>, JniError> {
    if obj.is_null() {
        return Ok(None);
    }
    let local = env.new_local_ref(obj)?;
    env.cast_local::<JString<'_>>(local)?.try_to_string(env).map(Some)
}

fn exception_message(env: &mut Env<'_>, exception: &JObject<'_>) -> Option<String> {
    let message = env
        .call_method(exception, jni_str!("getMessage"), jni_sig!("()Ljava/lang/String;"), &[])
        .and_then(JValueOwned::l)
        .and_then(|msg| string(env, &msg));
    if env.exception_check() {
        env.exception_clear();
    }
    message.ok().flatten()
}

fn http_exception_reason(env: &mut Env<'_>, exception: &JObject<'_>, message: Option<&str>) -> Reason {
    let is_network = env.is_instance_of(exception, jni_str!("android/net/http/NetworkException"));
    if env.exception_check() {
        env.exception_clear();
    }
    if !is_network.unwrap_or(false) {
        return Reason::Other;
    }
    let code = env.call_method(exception, jni_str!("getErrorCode"), jni_sig!("()I"), &[]).and_then(JValueOwned::i);
    if env.exception_check() {
        env.exception_clear();
    }
    if let Ok(code) = code {
        let policy_refusal = code == NETWORK_EXCEPTION_ERROR_OTHER
            && message.is_some_and(|m| {
                m.contains("ERR_CLEARTEXT_NOT_PERMITTED")
                    || m.contains("ERR_UNSAFE_PORT")
                    || m.contains("ERR_DISALLOWED_URL_SCHEME")
                    || m.contains("ERR_INVALID_URL")
                    || m.contains("ERR_INVALID_REDIRECT")
                    || m.contains("ERR_UNSAFE_REDIRECT")
            });
        if !policy_refusal {
            return Reason::Connection;
        }
    }
    Reason::Other
}

fn failure(env: &mut Env<'_>, error: &JniError) -> ResourceError {
    let Some(exception) = env.exception_occurred() else {
        return ResourceError::new(Reason::Other, format!("JNI failed: {error}"));
    };
    env.exception_clear();
    let msg = exception_message(env, &exception);
    let reason = http_exception_reason(env, &exception, msg.as_deref());
    let msg = msg.unwrap_or_else(|| "Error processing the request".to_owned());
    ResourceError::new(reason, msg)
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::{SocketAddr, TcpListener, TcpStream};
    use std::sync::atomic::AtomicBool;
    use std::sync::mpsc;

    use flate2::Compression;
    use flate2::write::GzEncoder;
    use httpmock::MockServer;

    use super::*;
    use crate::storage::resource::{Kind, Resource};
    use crate::storage::response::Response;

    fn answer_transport(
        transport: &dyn HttpTransport,
        resource: &Resource,
        headers: Vec<(String, String)>,
    ) -> Response {
        let (tx, rx) = mpsc::channel();
        let (_req, responder) = crate::storage::request::Request::once(move |r| {
            let _ = tx.send(r);
        });
        transport.start(TransferRequest::new(resource.clone(), headers, responder));
        rx.recv().expect("an answer")
    }

    /// Returns `false` on Android versions without `android.net.http.HttpEngine`;
    /// otherwise initializes `android::init` with ART's system `Context` inside
    /// `app_process` so `HttpEngine` runs for real on ART.
    fn init_http_engine_for_test() -> bool {
        let vm = mln_style::android::java_vm().expect("Android test host provides a JavaVM");
        vm.attach_current_thread(|env| -> Result<bool, JniError> {
            if env.find_class(jni_str!("android/net/http/HttpEngine$Builder")).is_err() {
                if env.exception_check() {
                    env.exception_clear();
                }
                return Ok(false);
            }
            let main_looper = env
                .call_static_method(
                    jni_str!("android/os/Looper"),
                    jni_str!("getMainLooper"),
                    jni_sig!("()Landroid/os/Looper;"),
                    &[],
                )?
                .l()?;
            if main_looper.is_null() {
                let _ = env.call_static_method(
                    jni_str!("android/os/Looper"),
                    jni_str!("prepareMainLooper"),
                    jni_sig!("()V"),
                    &[],
                );
                if env.exception_check() {
                    env.exception_clear();
                }
            }
            let thread = env
                .call_static_method(
                    jni_str!("android/app/ActivityThread"),
                    jni_str!("systemMain"),
                    jni_sig!("()Landroid/app/ActivityThread;"),
                    &[],
                )?
                .l()?;
            let context = env
                .call_method(&thread, jni_str!("getSystemContext"), jni_sig!("()Landroid/app/ContextImpl;"), &[])?
                .l()?;
            assert!(!context.is_null(), "system context must not be null");
            // SAFETY: valid JNIEnv* and live Context object on this thread.
            let init_res = unsafe { crate::storage::android::init(env.get_raw().cast(), context.as_raw().cast()) };
            init_res.expect("android::init succeeds with system context");
            assert!(shared_engine(env).is_some(), "HttpEngine must initialize when available");
            Ok(true)
        })
        .expect("JNI attach succeeds")
    }

    /// Spawns a one-shot TCP server that reads HTTP request headers, signals
    /// `on_request`, optionally writes `response`, and signals `on_eof` when
    /// the client closes the socket.
    fn spawn_raw_server(response: Option<&'static [u8]>) -> (SocketAddr, mpsc::Receiver<()>, mpsc::Receiver<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (req_tx, req_rx) = mpsc::channel();
        let (eof_tx, eof_rx) = mpsc::channel();
        let _ = std::thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else { return };
            let mut req = Vec::new();
            let mut buf = [0; 256];
            while !req.ends_with(b"\r\n\r\n") {
                let Ok(n) = stream.read(&mut buf) else { return };
                if n == 0 {
                    return;
                }
                req.extend_from_slice(&buf[..n]);
            }
            let _ = req_tx.send(());
            if let Some(response) = response {
                let _ = stream.write_all(response);
                let _ = stream.flush();
            }
            while stream.read(&mut buf).is_ok_and(|n| n != 0) {}
            let _ = eof_tx.send(());
        });
        (addr, req_rx, eof_rx)
    }

    #[test]
    fn url_request_transport_handles_transfers_redirects_ranges_timeouts_and_cancels() {
        if !init_http_engine_for_test() {
            return;
        }

        let fs = Transport::new(&Arc::from("MlnTest/1.0"));
        let server = MockServer::start();

        // 1. GET + default User-Agent + response headers + gzip decompression.
        server.mock(|when, then| {
            when.method("GET").path("/ok").header("User-Agent", "MlnTest/1.0");
            then.status(200).header("ETag", "\"e1\"").body("hello urlrequest");
        });
        let res = answer_transport(&fs, &Resource::new(Kind::Unknown, server.url("/ok")), Vec::new());
        assert_eq!(None, res.error_ref(), "{res:?}");
        assert_eq!(Some(b"hello urlrequest".as_slice()), res.data().map(|d| d.as_slice()));
        assert_eq!(Some("\"e1\""), res.etag.as_deref());

        let mut gz = GzEncoder::new(Vec::new(), Compression::default());
        gz.write_all(b"compressed payload").unwrap();
        let compressed = gz.finish().unwrap();
        server.mock(|when, then| {
            when.method("GET").path("/gz");
            then.status(200).header("Content-Encoding", "gzip").body(compressed.clone());
        });
        let res = answer_transport(&fs, &Resource::new(Kind::Unknown, server.url("/gz")), Vec::new());
        assert_eq!(None, res.error_ref(), "{res:?}");
        assert_eq!(Some(b"compressed payload".as_slice()), res.data().map(|d| d.as_slice()));

        // 2. Range request with Accept-Encoding: identity, plus 200-to-Range abort before body.
        server.mock(|when, then| {
            when.method("GET").path("/range").header("Range", "bytes=3-8").header("Accept-Encoding", "identity");
            then.status(206).header("Content-Range", "bytes 3-8/12").body("lo Wor");
        });
        let mut ranged = Resource::new(Kind::Unknown, server.url("/range"));
        ranged.data_range = Some((3, 8));
        let res = answer_transport(&fs, &ranged, Vec::new());
        assert_eq!(None, res.error_ref(), "{res:?}");
        assert_eq!(Some(b"lo Wor".as_slice()), res.data().map(|d| d.as_slice()));

        let (big_addr, _, big_eof_rx) = spawn_raw_server(Some(
            b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 1099511627776\r\n\r\npartial",
        ));
        let mut ignored_range = Resource::new(Kind::Unknown, format!("http://{big_addr}/big.pmtiles"));
        ignored_range.data_range = Some((3, 8));
        let res = answer_transport(&fs, &ignored_range, Vec::new());
        assert_eq!(Reason::Other, res.error_ref().expect("expected range error").reason);
        big_eof_rx.recv().unwrap();

        // 3. Same-origin redirect keeps host headers; cross-origin and
        // backslash-authority redirects drop them and restore default UA.
        let other = MockServer::start();
        let elsewhere = other.mock(|when, then| {
            when.method("GET").path("/final").header("User-Agent", "MlnTest/1.0").header_missing("X-Secret");
            then.status(200).body("cross-origin ok");
        });
        server.mock(|when, then| {
            when.method("GET").path("/same").header("X-Secret", "top").header("User-Agent", "Custom/2.0");
            then.status(302).header("Location", "/same-target");
        });
        let same_target = server.mock(|when, then| {
            when.method("GET").path("/same-target").header("X-Secret", "top").header("User-Agent", "Custom/2.0");
            then.status(302).header("Location", other.url("/final"));
        });
        let res = answer_transport(
            &fs,
            &Resource::new(Kind::Style, server.url("/same")),
            vec![("X-Secret".to_owned(), "top".to_owned()), ("User-Agent".to_owned(), "Custom/2.0".to_owned())],
        );
        assert_eq!(None, res.error_ref(), "{res:?}");
        assert_eq!(Some(b"cross-origin ok".as_slice()), res.data().map(|d| d.as_slice()));
        same_target.assert_calls(1);
        elsewhere.assert_calls(1);

        let backslash_elsewhere = other.mock(|when, then| {
            when.method("GET").path("/after-backslash").header("User-Agent", "MlnTest/1.0").header_missing("X-Secret");
            then.status(200).body("backslash stripped");
        });
        server.mock(|when, then| {
            when.method("GET").path(format!("/@{}/bs", other.address())).header("X-Secret", "top");
            then.status(302).header("Location", other.url("/after-backslash"));
        });
        let res = answer_transport(
            &fs,
            &Resource::new(Kind::Style, format!("http://{}\\@{}/bs", server.address(), other.address())),
            vec![("X-Secret".to_owned(), "top".to_owned()), ("User-Agent".to_owned(), "Custom/2.0".to_owned())],
        );
        assert_eq!(None, res.error_ref(), "{res:?}");
        assert_eq!(Some(b"backslash stripped".as_slice()), res.data().map(|d| d.as_slice()));
        backslash_elsewhere.assert_calls(1);

        // 4. NetworkException classification: refused & TLS -> Connection;
        // unsafe port & Chromium-rejected redirect -> Other.
        let closed_port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let res = answer_transport(
            &fs,
            &Resource::new(Kind::Unknown, format!("http://127.0.0.1:{closed_port}/refused")),
            Vec::new(),
        );
        assert_eq!(Reason::Connection, res.error_ref().expect("expected connection error").reason);

        let tls_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let tls_addr = tls_listener.local_addr().unwrap();
        let stop_tls = Arc::new(AtomicBool::new(false));
        let stop_tls_server = Arc::clone(&stop_tls);
        let _plain_server = std::thread::spawn(move || {
            while !stop_tls_server.load(Ordering::Relaxed) {
                if let Ok((mut stream, _)) = tls_listener.accept() {
                    let _ = stream.write_all(b"HTTP/1.1 400 Bad Request\r\n\r\n");
                    let _ = stream.flush();
                }
            }
        });
        let res = answer_transport(&fs, &Resource::new(Kind::Unknown, format!("https://{tls_addr}/tls")), Vec::new());
        stop_tls.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(tls_addr);
        assert_eq!(Reason::Connection, res.error_ref().expect("expected TLS error").reason);

        let res =
            answer_transport(&fs, &Resource::new(Kind::Unknown, "http://127.0.0.1:1/unsafe".to_owned()), Vec::new());
        assert_eq!(Reason::Other, res.error_ref().expect("expected unsafe-port refusal").reason);

        server.mock(|when, then| {
            when.method("GET").path("/bad-redirect");
            then.status(302).header("Location", "file:///etc/hosts");
        });
        let res = answer_transport(&fs, &Resource::new(Kind::Unknown, server.url("/bad-redirect")), Vec::new());
        assert_eq!(Reason::Other, res.error_ref().expect("expected unsafe redirect refusal").reason);

        // 5. Idle timeout aborts a stalled server with Reason::Connection.
        let (stall_addr, stall_req_rx, stall_eof_rx) = spawn_raw_server(None);
        let (stall_res_tx, stall_res_rx) = mpsc::channel();
        let (_stall_req, stall_responder) = crate::storage::request::Request::once(move |r| {
            let _ = stall_res_tx.send(r);
        });
        fs.start(TransferRequest::new(
            Resource::new(Kind::Unknown, format!("http://{stall_addr}/stall")),
            Vec::new(),
            stall_responder,
        ));
        stall_req_rx.recv().unwrap();
        let (expired, _) = take_overdue(&mut ACTIVE.lock(), Instant::now() + IDLE_TIMEOUT + Duration::from_secs(1));
        assert_eq!(expired.len(), 1);
        finish_expired(expired);
        let res = stall_res_rx.recv().unwrap();
        assert_eq!(Reason::Connection, res.error_ref().expect("expected idle timeout").reason);
        stall_eof_rx.recv().unwrap();

        // 6. Unread 404 cancels the UrlRequest immediately after headers.
        let (unread_addr, _, unread_eof_rx) = spawn_raw_server(Some(
            b"HTTP/1.1 404 Not Found\r\nConnection: close\r\nContent-Length: 1048576\r\n\r\npartial",
        ));
        let res =
            answer_transport(&fs, &Resource::new(Kind::Unknown, format!("http://{unread_addr}/missing")), Vec::new());
        assert_eq!(Reason::NotFound, res.error_ref().expect("expected 404").reason);
        unread_eof_rx.recv().unwrap();

        // 7. Dropping the request cancels an in-flight transfer before any timeout.
        let cancel_fs = Transport::with_idle_timeout(&Arc::from("MlnTest/1.0"), Duration::from_secs(3_600));
        let (hang_addr, req_rx_rx, eof_rx) = spawn_raw_server(None);
        let (req, responder) = crate::storage::request::Request::once(|_| {});
        cancel_fs.start(TransferRequest::new(
            Resource::new(Kind::Unknown, format!("http://{hang_addr}/hang")),
            Vec::new(),
            responder,
        ));
        req_rx_rx.recv().unwrap();
        drop(req);
        eof_rx.recv().unwrap();
    }
}
