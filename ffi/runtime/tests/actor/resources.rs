// Resource providers, the resource transform, the cache database and
// offline regions.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::channel;

use httpmock::MockServer;
use mln_engine::storage::offline::{OfflineRegionDownloadState, OfflineTilePyramidRegionDefinition};
use mln_engine::storage::resource::Kind;
use mln_engine::storage::resource_transform::Transformed;
use mln_engine::storage::response::Caching;
use mln_engine::storage::{ResourceError, Response};
use mln_runtime::{
    CacheDatabaseOperation, ErrorKind, EventMask, EventSource, OfflineRegionUpdate, Reply, ResourceProvider,
    ResourceRequest, Runtime, RuntimeEventKind, RuntimeOptions,
};
use mln_style::geo::{LatLng, LatLngBounds};

use crate::support::{EMPTY_STYLE, EventLog, TempDir, map, online_options, runtime, start, wait, wait_err};

fn style_response() -> Response {
    Response::ok(Arc::new(EMPTY_STYLE.as_bytes().to_vec()))
}

#[test]
fn a_provider_serves_a_scheme_the_library_cant_load() {
    let runtime = runtime();
    let seen = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let record = Arc::clone(&seen);
    wait(|r| {
        runtime.set_resource_provider(
            move |request: ResourceRequest| {
                record.lock().push((request.resource().kind, request.resource().url.clone()));
                assert!(!request.is_cancelled());
                request.respond(style_response()).unwrap();
            },
            r,
        )
    });
    let map = map(&runtime);
    wait(|r| map.set_style_url("custom://styles/empty", r));
    assert_eq!(vec![(Kind::Style, "custom://styles/empty".to_owned())], *seen.lock());
    assert_eq!(EMPTY_STYLE, wait(|r| map.loaded_style_json(r)));
}

#[test]
fn a_provider_answers_later_from_another_thread() {
    let runtime = runtime();
    let (requests, received) = channel();
    wait(|r| runtime.set_resource_provider(move |request: ResourceRequest| requests.send(request).unwrap(), r));
    let map = map(&runtime);
    let style = start(|r| map.set_style_url("custom://late", r));
    received.recv().unwrap().respond(style_response()).unwrap();
    style.wait().unwrap();
}

/// Hands each request to the test, then stays in the call until the test
/// opens its gate, as a provider thread that the system preempts there
/// does.
struct Lingering {
    requests: std::sync::mpsc::Sender<ResourceRequest>,
    gate: parking_lot::Mutex<std::sync::mpsc::Receiver<()>>,
    dropped: Arc<AtomicBool>,
}

impl ResourceProvider for Lingering {
    fn request(&self, request: ResourceRequest) {
        self.requests.send(request).unwrap();
        let _ = self.gate.lock().recv();
    }
}

impl Drop for Lingering {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::SeqCst);
    }
}

#[test]
fn a_replacement_completes_after_the_call_to_the_provider_it_replaces() {
    let runtime = runtime();
    let (requests, received) = channel();
    let (open, gate) = channel();
    let dropped = Arc::new(AtomicBool::new(false));
    let provider = Lingering { requests, gate: parking_lot::Mutex::new(gate), dropped: Arc::clone(&dropped) };
    wait(|r| runtime.set_resource_provider(provider, r));
    let map = map(&runtime);
    let style = start(|r| map.set_style_url("custom://lingering", r));
    let request = received.recv().unwrap();

    // A host frees a provider's state on its release, so once the provider is
    // replaced, nothing may still be calling it. The call returns once the
    // replacement is on its way.
    let cleared = start(|r| runtime.clear_resource_provider(r));
    // While the call stays in the provider, the replacement neither drops it
    // nor completes.
    assert!(matches!(cleared.try_recv(), Err(std::sync::mpsc::TryRecvError::Empty)));
    assert!(!dropped.load(Ordering::SeqCst));
    drop(open);
    cleared.wait().unwrap();
    assert!(dropped.load(Ordering::SeqCst));
    request.respond(style_response()).unwrap();
    style.wait().unwrap();
}

/// Serves only the URLs under a prefix.
struct Routed {
    prefix: &'static str,
    served: Arc<AtomicUsize>,
}

impl ResourceProvider for Routed {
    fn serves(&self, _kind: Kind, url: &str) -> bool {
        url.starts_with(self.prefix)
    }

    fn request(&self, request: ResourceRequest) {
        self.served.fetch_add(1, Ordering::SeqCst);
        request.respond(style_response()).unwrap();
    }
}

#[test]
fn a_provider_passes_through_or_leaves_what_it_doesnt_serve() {
    let server = MockServer::start();
    let style = server.mock(|when, then| {
        when.method("GET").path("/style.json");
        then.status(200).body(EMPTY_STYLE);
    });
    let runtime = runtime();
    let served = Arc::new(AtomicUsize::new(0));
    wait(|r| runtime.set_resource_provider(Routed { prefix: "custom://", served: Arc::clone(&served) }, r));
    let map = map(&runtime);
    wait(|r| map.set_style_url(server.url("/style.json"), r));
    assert_eq!((0, 1), (served.load(Ordering::SeqCst), style.calls()));

    wait(|r| runtime.set_resource_provider(|request: ResourceRequest| request.pass_through().unwrap(), r));
    wait(|r| runtime.run_cache_database_operation(CacheDatabaseOperation::Clear, r));
    wait(|r| map.set_style_url(server.url("/style.json?again"), r));
    assert_eq!(2, style.calls());

    wait(|r| runtime.clear_resource_provider(r));
    assert_eq!(ErrorKind::Failed, wait_err(|r| map.set_style_url("custom://styles/empty", r)).kind());
}

#[test]
fn a_request_dropped_unanswered_fails() {
    let runtime = runtime();
    wait(|r| runtime.set_resource_provider(drop::<ResourceRequest>, r));
    let map = map(&runtime);
    let error = wait_err(|r| map.set_style_url("custom://dropped", r));
    assert_eq!(ErrorKind::Failed, error.kind());
    assert!(error.message().contains("without a response"), "{}", error.message());
}

#[test]
fn a_scheme_that_nothing_loads_fails_and_says_why() {
    let runtime = runtime();
    let map = map(&runtime);
    let error = wait_err(|r| map.set_style_url("jar://user:password@archive/style.json?access_token=secret#token", r));
    assert!(error.message().contains(r#"unsupported URL scheme "jar""#), "{}", error.message());
    assert!(error.message().contains(r#""jar://archive/style.json""#), "{}", error.message());
    assert!(error.message().contains("register a resource provider"), "{}", error.message());
    for secret in ["user", "password", "access_token", "secret"] {
        assert!(!error.message().contains(secret), "{}", error.message());
    }

    wait(|r| runtime.set_resource_provider(|request: ResourceRequest| request.pass_through().unwrap(), r));
    let error = wait_err(|r| map.set_style_url("jar:file:/packaged/style.json", r));
    assert!(error.message().contains("the registered resource provider declined"), "{}", error.message());
}

#[test]
fn a_not_modified_answer_delivers_the_cached_copy() {
    let dir = TempDir::new();
    let options = RuntimeOptions { cache_path: Some(dir.path("cache.db")), ..RuntimeOptions::default() };
    let runtime = Runtime::new(&options).unwrap();
    let revalidations = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&revalidations);
    wait(|r| {
        runtime.set_resource_provider(
            move |request: ResourceRequest| {
                if let Some(prior) = request.resource().prior.as_ref().filter(|p| p.withheld.is_some()) {
                    counted.fetch_add(1, Ordering::SeqCst);
                    assert_eq!(Some("\"v1\""), prior.etag.as_deref());
                    request.respond(Response::not_modified()).unwrap();
                } else {
                    // A copy that the cache keeps, but must check before each use.
                    let caching = Caching {
                        expires: Some(mln_engine::storage::chrono::Timestamp::from_secs(1)),
                        must_revalidate: true,
                    };
                    let mut response = style_response();
                    response.etag = Some("\"v1\"".to_owned());
                    response.caching = caching;
                    request.respond(response).unwrap();
                }
            },
            r,
        )
    });
    let first = map(&runtime);
    wait(|r| first.set_style_url("custom://cached", r));
    let second = map(&runtime);
    wait(|r| second.set_style_url("custom://cached", r));
    assert_eq!(EMPTY_STYLE, wait(|r| second.loaded_style_json(r)));
    assert_eq!(1, revalidations.load(Ordering::SeqCst));
}

#[test]
fn a_cancelled_request_calls_back_and_takes_no_answer() {
    let runtime = runtime();
    let (requests, held) = channel();
    wait(|r| runtime.set_resource_provider(move |request: ResourceRequest| requests.send(request).unwrap(), r));
    let map = map(&runtime);
    let load = start(|r| map.set_style_url("custom://never", r));
    let request = held.recv().unwrap();
    let (cancelled, on_cancel) = channel();
    request.on_cancel(move || cancelled.send(()).unwrap()).unwrap();
    assert_eq!(ErrorKind::InvalidState, request.on_cancel(|| {}).unwrap_err().kind());

    // A new style load drops the first one's request.
    wait(|r| map.set_style_json(EMPTY_STYLE, r));
    assert_eq!(ErrorKind::Cancelled, load.wait().unwrap_err().kind());
    on_cancel.recv().unwrap();
    assert!(request.is_cancelled());
    assert_eq!(ErrorKind::Cancelled, request.on_cancel(|| {}).unwrap_err().kind());
    assert_eq!(ErrorKind::InvalidState, request.respond(style_response()).unwrap_err().kind());
}

#[test]
fn a_resource_transform_rewrites_adds_headers_or_fails_requests() {
    let server = MockServer::start();
    let style = server.mock(|when, then| {
        when.method("GET").path("/style.json").header("x-token", "secret").header("user-agent", "CustomApp/1.0");
        then.status(200).body(EMPTY_STYLE);
    });
    let runtime = runtime();
    let base = server.base_url();
    wait(|r| {
        runtime.set_resource_transform(
            move |kind, url, done| {
                if url.contains("blocked") {
                    done(Err(ResourceError::new(
                        mln_engine::storage::response::Reason::Other,
                        "blocked by the transform",
                    )));
                } else {
                    assert_eq!(Kind::Style, kind);
                    done(Ok(Transformed {
                        url: Some(url.replace("http://nowhere.invalid", &base)),
                        headers: vec![
                            ("X-Token".to_owned(), "secret".to_owned()),
                            ("User-Agent".to_owned(), "CustomApp/1.0".to_owned()),
                            ("Range".to_owned(), "bytes=0-1".to_owned()),
                        ],
                    }));
                }
            },
            r,
        )
    });
    let map = map(&runtime);
    wait(|r| map.set_style_url("http://nowhere.invalid/style.json", r));
    assert_eq!(1, style.calls());
    let error = wait_err(|r| map.set_style_url("http://nowhere.invalid/blocked.json", r));
    assert!(error.message().contains("blocked by the transform"), "{}", error.message());

    wait(|r| runtime.clear_resource_transform(r));
    assert_eq!(ErrorKind::Failed, wait_err(|r| map.set_style_url("http://nowhere.invalid/style.json?2", r)).kind());
    assert_eq!(ErrorKind::Failed, wait_err(|r| map.set_style_url(server.url("/style.json?3"), r)).kind());
}

#[test]
fn runtime_user_agent_is_validated_and_sent() {
    for bad in ["", "   ", "bad\r\nagent", "café/1.0"] {
        let error = Runtime::new(&RuntimeOptions { user_agent: Some(bad.to_owned()), ..RuntimeOptions::default() })
            .unwrap_err();
        assert_eq!(ErrorKind::InvalidArgument, error.kind(), "{bad:?}");
    }

    let server = MockServer::start();
    let default_req = server.mock(|when, then| {
        when.method("GET").path("/default.json").header("user-agent", "io.openbeta");
        then.status(200).body(EMPTY_STYLE);
    });
    let override_req = server.mock(|when, then| {
        when.method("GET").path("/override.json").header("user-agent", "PerHost/2.0");
        then.status(200).body(EMPTY_STYLE);
    });
    let runtime = crate::support::TestRuntime(
        Runtime::new(&RuntimeOptions { user_agent: Some("io.openbeta".to_owned()), ..online_options() }).unwrap(),
    );
    let map = map(&runtime);
    wait(|r| map.set_style_url(server.url("/default.json"), r));
    assert_eq!(1, default_req.calls());

    wait(|r| {
        runtime.set_resource_transform(
            |_, _, done| {
                done(Ok(Transformed { url: None, headers: vec![("User-Agent".to_owned(), "PerHost/2.0".to_owned())] }));
            },
            r,
        )
    });
    wait(|r| map.set_style_url(server.url("/override.json"), r));
    assert_eq!(1, override_req.calls());
}

/// The runtime's cache operations run on the cache that its maps load
/// through, the database or, with `memory-cache` and without `sqlite-cache`,
/// the in-memory cache, and complete once they ran; what each does to the
/// cache is the cache's own contract.
#[cfg(any(has_cache_database, has_memory_cache))]
#[test]
fn cache_operations_reach_the_cache_that_maps_load_through() {
    let server = MockServer::start();
    let style = server.mock(|when, then| {
        when.method("GET").path("/style.json");
        then.status(200).header("Cache-Control", "max-age=3600").body(EMPTY_STYLE);
    });
    let dir = TempDir::new();
    let cache_path = cfg!(has_cache_database).then(|| dir.path("cache.db"));
    let runtime = Runtime::new(&RuntimeOptions { cache_path, ..online_options() }).unwrap();
    let map = map(&runtime);
    let load = || wait(|r| map.set_style_url(server.url("/style.json"), r));

    load();
    load();
    assert_eq!(1, style.calls());
    wait(|r| runtime.run_cache_database_operation(CacheDatabaseOperation::Pack, r));
    load();
    assert_eq!(1, style.calls());
    wait(|r| runtime.run_cache_database_operation(CacheDatabaseOperation::Clear, r));
    load();
    assert_eq!(2, style.calls());
    wait(|r| runtime.run_cache_database_operation(CacheDatabaseOperation::Reset, r));
    load();
    assert_eq!(3, style.calls());
    wait(|r| runtime.run_cache_database_operation(CacheDatabaseOperation::Invalidate, r));

    wait(|r| map.release(r));
    wait(|r| runtime.release(r));
}

#[test]
fn cache_settings_sent_before_the_first_map_reach_its_requests() {
    let server = MockServer::start();
    let style = server.mock(|when, then| {
        when.method("GET").path("/style.json");
        then.status(200).header("Cache-Control", "max-age=3600").body(EMPTY_STYLE);
    });
    let dir = TempDir::new();
    let options = RuntimeOptions { cache_path: Some(dir.path("cache.db")), ..online_options() };
    let runtime = Runtime::new(&options).unwrap();
    // A cache of no size keeps nothing while the database has no regions.
    wait(|r| runtime.set_maximum_ambient_cache_size(0, r));
    assert_eq!(0, wait(|r| runtime.offline().regions(r)).len());
    let map = map(&runtime);
    wait(|r| map.set_style_url(server.url("/style.json"), r));
    wait(|r| map.set_style_url(server.url("/style.json"), r));
    assert_eq!(2, style.calls());
    wait(|r| map.release(r));
    wait(|r| runtime.release(r));
}

#[test]
fn a_runtime_without_maps_runs_cache_and_offline_calls_and_releases() {
    let untouched = runtime();
    wait(|r| untouched.release(r));

    let runtime = runtime();
    assert_eq!(0, wait(|r| runtime.offline().regions(r)).len());
    wait(|r| runtime.set_maximum_ambient_cache_size(1 << 20, r));
    wait(|r| runtime.run_cache_database_operation(CacheDatabaseOperation::Clear, r));
    wait(|r| runtime.release(r));
}

/// A provider that holds the thread that drops it, the runtime's, until its
/// gate opens.
struct Gate {
    entered: std::sync::mpsc::Sender<()>,
    gate: parking_lot::Mutex<std::sync::mpsc::Receiver<()>>,
}

impl ResourceProvider for Gate {
    fn request(&self, _request: ResourceRequest) {}
}

impl Drop for Gate {
    fn drop(&mut self) {
        let _ = self.entered.send(());
        let _ = self.gate.lock().recv();
    }
}

#[test]
fn an_offline_operation_sent_before_a_release_completes_first() {
    let dir = TempDir::new();
    let cache = dir.path("release.db");
    let bounds = LatLngBounds::hull(LatLng::new(1.0, 2.0).unwrap(), LatLng::new(3.0, 4.0).unwrap());
    let definition =
        OfflineTilePyramidRegionDefinition::new("custom://style.json", bounds, 0.0, 0.0, 1.0, false).unwrap().into();
    let runtime =
        Runtime::new(&RuntimeOptions { cache_path: Some(cache.clone()), ..RuntimeOptions::default() }).unwrap();
    // The gate holds the runtime's thread until the release is sent, so the
    // release reaches the thread before the database's answer: a replaced
    // provider is dropped there.
    let (open, gate) = channel::<()>();
    let (entered, parked) = channel::<()>();
    wait(|r| runtime.set_resource_provider(Gate { entered, gate: parking_lot::Mutex::new(gate) }, r));
    let cleared = start(|r| runtime.clear_resource_provider(r));
    parked.recv().unwrap();
    let (record, order) = channel();
    let record_created = record.clone();
    runtime
        .offline()
        .create_region(
            definition,
            b"raced".to_vec(),
            Reply::callback(move |result| {
                drop(record_created.send(result.map(|_| "created").map_err(mln_runtime::Error::into_message)));
            }),
        )
        .unwrap();
    runtime
        .release(Reply::callback(move |result| {
            drop(record.send(result.map(|()| "released").map_err(mln_runtime::Error::into_message)));
        }))
        .unwrap();
    drop(open);
    cleared.wait().unwrap();
    let next = || order.recv().unwrap();
    assert_eq!([Ok("created"), Ok("released")], [next(), next()]);

    let reopened = Runtime::new(&RuntimeOptions { cache_path: Some(cache), ..RuntimeOptions::default() }).unwrap();
    assert_eq!(1, wait(|r| reopened.offline().regions(r)).len());
    wait(|r| reopened.release(r));
}

#[test]
fn a_merge_takes_only_a_readable_database_file() {
    let dir = TempDir::new();
    let side = dir.path("side.db");
    let missing = dir.path("missing.db");
    let bounds = LatLngBounds::hull(LatLng::new(1.0, 2.0).unwrap(), LatLng::new(3.0, 4.0).unwrap());
    let definition =
        OfflineTilePyramidRegionDefinition::new("custom://style.json", bounds, 0.0, 0.0, 1.0, false).unwrap().into();
    let writer = Runtime::new(&RuntimeOptions { cache_path: Some(side.clone()), ..RuntimeOptions::default() }).unwrap();
    wait(|r| writer.offline().create_region(definition, b"side".to_vec(), r));
    wait(|r| writer.release(r));

    let runtime = runtime();
    let offline = runtime.offline();
    for path in [missing.to_str().unwrap(), "", ":memory:", "file::memory:"] {
        let error = offline.merge_regions(path, Reply::ignore()).unwrap_err();
        assert_eq!(ErrorKind::InvalidArgument, error.kind(), "{path}");
        assert!(error.message().contains("readable database file"), "{}", error.message());
    }
    assert!(!missing.exists());
    let merged = wait(|r| offline.merge_regions(side.to_str().unwrap(), r));
    assert_eq!(vec![b"side".to_vec()], merged.iter().map(|region| region.metadata.clone()).collect::<Vec<_>>());
    assert_eq!(merged, wait(|r| offline.regions(r)));
}

#[test]
fn an_offline_region_downloads_and_reports_its_progress() {
    let server = MockServer::start();
    server.mock(|when, then| {
        when.method("GET").path("/style.json");
        then.status(200).body(EMPTY_STYLE);
    });
    let dir = TempDir::new();
    let options = RuntimeOptions { cache_path: Some(dir.path("cache.db")), ..online_options() };
    let runtime = Runtime::new(&options).unwrap();
    let log = EventLog::install(&runtime);
    let offline = runtime.offline();

    let bounds = LatLngBounds::hull(LatLng::new(1.0, 2.0).unwrap(), LatLng::new(3.0, 4.0).unwrap());
    let definition = OfflineTilePyramidRegionDefinition::new(server.url("/style.json"), bounds, 0.0, 0.0, 1.0, false)
        .unwrap()
        .into();
    let region = wait(|r| offline.create_region(definition, b"one".to_vec(), r));
    let id = region.id;
    assert_eq!(vec![region.clone()], wait(|r| offline.regions(r)));
    assert_eq!(Some(region), wait(|r| offline.region(id, r)));
    assert_eq!(None, wait(|r| offline.region(id + 1, r)));
    let renamed = OfflineRegionUpdate { metadata: Some(b"two".to_vec()), ..OfflineRegionUpdate::default() };
    assert_eq!(b"two", wait(|r| offline.update_region(id, renamed, r)).metadata.as_slice());
    assert_eq!(b"two", wait(|r| offline.update_region(id, OfflineRegionUpdate::default(), r)).metadata.as_slice());

    let observe_all = OfflineRegionUpdate { observed_events: Some(EventMask::ALL), ..OfflineRegionUpdate::default() };
    assert_eq!(ErrorKind::InvalidArgument, offline.update_region(id, observe_all, Reply::ignore()).unwrap_err().kind());
    wait(|r| {
        offline.update_region(
            id,
            OfflineRegionUpdate {
                observed_events: Some(EventMask::ALL_RUNTIME_EVENTS),
                download_state: Some(OfflineRegionDownloadState::Active),
                ..OfflineRegionUpdate::default()
            },
            r,
        )
    });
    let done = log.wait_for(|event| {
        matches!(&event.kind, RuntimeEventKind::OfflineRegionStatusChanged { region_id, status }
            if *region_id == id && status.complete() && status.download_state == OfflineRegionDownloadState::Inactive)
    });
    assert_eq!(EventSource::Runtime, done.source);
    assert!(wait(|r| offline.region_status(id, r)).complete());

    // The style came without caching headers, so it was stale on arrival,
    // and stays usable.
    let expiry = wait(|r| offline.region_expiry(id, r));
    assert!(expiry.stale_after.is_some());
    assert_eq!(None, expiry.usable_offline_until);
    assert_eq!((1, 0), (expiry.stale_resource_count, expiry.unusable_resource_count));

    wait(|r| offline.invalidate_region(id, r));
    wait(|r| offline.delete_region(id, r));
    assert_eq!(wait(|r| offline.regions(r)), Vec::<mln_engine::storage::offline::OfflineRegion>::new());
    assert_eq!(ErrorKind::NotFound, wait_err(|r| offline.region_status(id, r)).kind());
    assert_eq!(ErrorKind::NotFound, wait_err(|r| offline.region_expiry(id, r)).kind());
    assert_eq!(ErrorKind::NotFound, wait_err(|r| offline.delete_region(id, r)).kind());
    for update in [
        OfflineRegionUpdate::default(),
        OfflineRegionUpdate { observed_events: Some(EventMask::NONE), ..OfflineRegionUpdate::default() },
        OfflineRegionUpdate { metadata: Some(Vec::new()), ..OfflineRegionUpdate::default() },
    ] {
        assert_eq!(ErrorKind::NotFound, wait_err(|r| offline.update_region(id, update, r)).kind());
    }
    wait(|r| runtime.release(r));
}
