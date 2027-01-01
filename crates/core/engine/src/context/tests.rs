use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use mln_style::error::ErrorKind;

use super::{Context, ContextOptions, network_mode, network_status, set_network_mode};
use crate::resources::{CacheDatabaseOperation, ResourceProvider, ResourceRequest};
use crate::storage::network_status::{NetworkMode, NetworkStatus};
use crate::storage::resource::Kind;
use crate::storage::resource_transform::Transformed;
use crate::storage::{FileSourceExt, Resource, Response};

fn registry() -> Arc<crate::Registry> {
    crate::tests::registry()
}

fn test_context() -> Context {
    let options =
        ContextOptions { network_status: Some(Arc::new(NetworkStatus::default())), ..ContextOptions::default() };
    Context::with_registry(&options, registry()).expect("create context")
}

#[test]
fn automatic_worker_limit_leaves_room_for_rendering_and_scales_with_parallelism() {
    let limit = |n| super::default_pool_threads(NonZeroUsize::new(n).unwrap());
    assert_eq!(limit(1), 1);
    assert_eq!(limit(2), 1);
    assert_eq!(limit(3), 2);
    assert_eq!(limit(4), 2);
    assert_eq!(limit(6), 4);
    assert_eq!(limit(8), 6);
    assert_eq!(limit(12), 10);
    assert_eq!(limit(32), 30);
}

#[test]
fn explicit_worker_limit_replaces_the_automatic_limit() {
    for count in [1, 12] {
        let options = ContextOptions { worker_thread_count: NonZeroUsize::new(count), ..ContextOptions::default() };
        let context = Context::with_registry(&options, registry()).unwrap();
        assert_eq!(context.pool().threads(), count);
    }
}

#[test]
fn context_validates_options() {
    // Invalid user agent fails upfront.
    let bad_ua = ContextOptions {
        user_agent: Some("bad\r\nagent".to_owned()),
        network_status: Some(Arc::new(NetworkStatus::default())),
        ..ContextOptions::default()
    };
    let err = Context::with_registry(&bad_ua, registry()).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidArgument);

    // Unwritable cache path fails upfront.
    let bad_path = ContextOptions {
        cache_path: Some(std::path::PathBuf::from("/nonexistent_dir_mln_ctx_test/cache.db")),
        network_status: Some(Arc::new(NetworkStatus::default())),
        ..ContextOptions::default()
    };
    let err = Context::with_registry(&bad_path, registry()).unwrap_err();
    #[cfg(has_cache_database)]
    assert_eq!(err.kind(), ErrorKind::InvalidArgument);
    #[cfg(not(has_cache_database))]
    assert_eq!(err.kind(), ErrorKind::Unsupported);
}

#[test]
fn context_clone_shares_state_and_no_actor_thread_needed() {
    let ctx = test_context();
    let cloned = ctx.clone();
    assert!(Arc::ptr_eq(ctx.registry(), cloned.registry()));
    assert!(Arc::ptr_eq(ctx.glyph_cache(), cloned.glyph_cache()));

    // Global network mode round-trip.
    let prev = network_mode();
    set_network_mode(NetworkMode::Offline);
    assert_eq!(network_mode(), NetworkMode::Offline);
    assert_eq!(network_status(), crate::storage::network_status::Status::Offline);
    set_network_mode(prev);
}

#[test]
fn context_resource_provider_serves_and_drops_replaced() {
    struct TrackedProvider {
        body: &'static [u8],
        dropped: Arc<AtomicBool>,
        calls: Arc<AtomicUsize>,
    }

    impl Drop for TrackedProvider {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    impl ResourceProvider for TrackedProvider {
        fn serves(&self, _kind: Kind, url: &str) -> bool {
            url.starts_with("custom://")
        }

        fn request(&self, request: ResourceRequest) {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let _ = request.respond(Response::ok(Arc::new(self.body.to_vec())));
        }
    }

    let ctx = test_context();
    let dropped_first = Arc::new(AtomicBool::new(false));
    let calls_first = Arc::new(AtomicUsize::new(0));
    ctx.set_resource_provider(TrackedProvider {
        body: b"hello-v1",
        dropped: Arc::clone(&dropped_first),
        calls: Arc::clone(&calls_first),
    });

    let fs = ctx.file_source();
    let (tx, rx) = std::sync::mpsc::channel();
    let _req = fs.request(
        &Resource::style("custom://style.json"),
        Box::new(move |resp| {
            let _ = tx.send(resp);
        }),
    );
    let resp = rx.recv().expect("response");
    assert_eq!(resp.data().map(|d| d.as_slice()), Some(b"hello-v1".as_slice()));
    assert_eq!(calls_first.load(Ordering::SeqCst), 1);

    // Replacing the provider drops the previous one outside any lock.
    ctx.clear_resource_provider();
    assert!(dropped_first.load(Ordering::SeqCst));
}

#[test]
fn context_transforms_and_cache_operations() {
    let ctx = test_context();

    ctx.set_resource_transform(|_kind, _url, done| done(Ok(Transformed::default())));
    ctx.clear_resource_transform();

    let op_res = ctx.run_cache_database_operation(CacheDatabaseOperation::Clear);
    let size_res = ctx.set_maximum_ambient_cache_size(1024 * 1024);

    #[cfg(any(has_cache_database, has_memory_cache))]
    {
        op_res.expect("clear ambient cache");
        size_res.expect("set ambient cache size");
        ctx.run_cache_database_operation(CacheDatabaseOperation::Invalidate).expect("invalidate");
        ctx.run_cache_database_operation(CacheDatabaseOperation::Pack).expect("pack");
        ctx.run_cache_database_operation(CacheDatabaseOperation::Reset).expect("reset");
    }
    #[cfg(not(any(has_cache_database, has_memory_cache)))]
    {
        assert_eq!(op_res.unwrap_err().kind(), ErrorKind::Unsupported);
        assert_eq!(size_res.unwrap_err().kind(), ErrorKind::Unsupported);
    }
}

#[cfg(has_cache_database)]
#[test]
fn context_offline_regions_crud_and_merge() {
    use mln_style::geo::{LatLng, LatLngBounds};

    use crate::storage::offline::{
        OfflineRegionDefinition, OfflineRegionDownloadState, OfflineTilePyramidRegionDefinition,
    };

    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("main.db");
    let side_path = dir.path().join("side.db");

    let make_ctx = |path: std::path::PathBuf| {
        Context::with_registry(
            &ContextOptions {
                cache_path: Some(path),
                network_status: Some(Arc::new(NetworkStatus::default())),
                ..ContextOptions::default()
            },
            registry(),
        )
        .expect("context")
    };

    let def = |style_url: &str| {
        OfflineRegionDefinition::TilePyramid(OfflineTilePyramidRegionDefinition {
            style_url: style_url.to_owned(),
            bounds: LatLngBounds::hull(LatLng::new(0.0, 0.0).unwrap(), LatLng::new(1.0, 1.0).unwrap()),
            min_zoom: 0.0,
            max_zoom: 2.0,
            pixel_ratio: 1.0,
            include_ideographs: false,
        })
    };

    // Populate side database first and drop it so SQLite flushes cleanly.
    {
        let side = make_ctx(side_path.clone());
        let offline = side.offline().expect("side offline");
        offline.create_region(&def("https://example.com/side.json"), &b"side-meta".to_vec()).expect("create side");
    }

    let ctx = make_ctx(db_path);
    let offline = ctx.offline().expect("main offline");

    // Empty initially.
    assert_eq!(offline.regions().expect("regions").len(), 0);

    // Create + read + update metadata + status + expiry + observer + download state + invalidate.
    let created = offline.create_region(&def("https://example.com/main.json"), &b"v1".to_vec()).expect("create");
    let fetched = offline.region(created.id).expect("get").expect("exists");
    assert_eq!(fetched.metadata, b"v1");

    let updated = offline.update_region_metadata(created.id, &b"v2".to_vec()).expect("update metadata");
    assert_eq!(updated.metadata, b"v2");

    let status = offline.region_status(created.id).expect("status");
    assert_eq!(status.download_state, OfflineRegionDownloadState::Inactive);
    let _expiry = offline.region_expiry(created.id).expect("expiry");

    offline.set_region_observer(created.id, None).expect("set observer");
    offline.set_region_download_state(created.id, OfflineRegionDownloadState::Inactive).expect("set download state");
    offline.invalidate_region(created.id).expect("invalidate");

    // Merge rejects bad paths.
    assert_eq!(offline.merge_regions("").unwrap_err().kind(), ErrorKind::InvalidArgument);
    assert_eq!(offline.merge_regions(":memory:").unwrap_err().kind(), ErrorKind::InvalidArgument);

    // Merge from valid side database.
    let merged = offline.merge_regions(side_path.to_str().expect("utf8")).expect("merge");
    assert_eq!(merged.len(), 1);
    assert_eq!(offline.regions().expect("regions after merge").len(), 2);

    // Delete removes the region.
    offline.delete_region(created.id).expect("delete");
    assert!(offline.region(created.id).expect("get deleted").is_none());
}

#[cfg(not(has_cache_database))]
#[test]
fn context_offline_is_unsupported_without_sqlite_cache() {
    let ctx = test_context();
    assert_eq!(ctx.offline().err().expect("unsupported").kind(), ErrorKind::Unsupported);
}
