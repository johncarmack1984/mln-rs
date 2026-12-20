// An in-memory ambient cache for native builds without SQLite. It follows the
// rules of the SQLite ambient cache (`offline_database::resources`), but has
// no offline regions.

use std::sync::Arc;

use parking_lot::Mutex;

use crate::exec::pool::{Pool, TaskGroup};
use crate::lru::Lru;
use crate::storage::cache_policy::{can_cache, is_storable, resource_url};
use crate::storage::chrono::{Timestamp, now};
use crate::storage::constants::DEFAULT_MAX_CACHE_SIZE;
use crate::storage::file_source::{Cache, FileSource};
use crate::storage::request::Responder;
use crate::storage::resource::{Resource, StoragePolicy, TileFormat};
use crate::storage::response::{Caching, Data, Response, ResponseBody};

/// Bytes counted per entry on top of its data, key and etag.
const ENTRY_OVERHEAD: u64 = 128;

/// Cache key for the in-memory cache: tiles by their
/// [`TileKey`](crate::storage::resource::TileKey), other resources by URL
/// plus optional byte range.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum CacheKey {
    Tile { url_template: String, pixel_ratio: u8, z: u8, x: u32, y: u32, format: TileFormat },
    Resource(String),
}

impl CacheKey {
    fn of(resource: &Resource) -> Self {
        match resource.tile_key() {
            Some(tile) => CacheKey::Tile {
                url_template: tile.template.to_owned(),
                pixel_ratio: tile.pixel_ratio,
                z: tile.z,
                x: tile.x,
                y: tile.y,
                format: tile.format,
            },
            None => CacheKey::Resource(resource_url(resource)),
        }
    }

    fn size(&self) -> u64 {
        match self {
            CacheKey::Tile { url_template: url, .. } | CacheKey::Resource(url) => url.len() as u64,
        }
    }
}

/// A cached response stored inside [`MemoryCache`].
struct Entry {
    data: Option<Data>,
    etag: Option<String>,
    modified: Option<Timestamp>,
    caching: Caching,
}

impl Entry {
    fn response(&self) -> Response {
        Response {
            body: match &self.data {
                Some(data) => ResponseBody::Data(Arc::clone(data)),
                None => ResponseBody::NoContent,
            },
            etag: self.etag.clone(),
            modified: self.modified,
            caching: self.caching,
            no_store: false,
            total_size: None,
        }
    }

    fn size(&self, key: &CacheKey) -> u64 {
        self.data.as_ref().map_or(0, |data| data.len() as u64)
            + key.size()
            + self.etag.as_ref().map_or(0, |etag| etag.len() as u64)
            + ENTRY_OVERHEAD
    }
}

struct Store {
    lru: Lru<CacheKey, Entry>,
}

impl Store {
    fn get(&mut self, key: &CacheKey) -> Option<Response> {
        self.lru.get(key).map(Entry::response)
    }

    fn put(&mut self, key: CacheKey, response: &Response) {
        // A 304 refreshes the caching rules and updated validators of an
        // existing entry without overwriting its stored bytes.
        if response.is_not_modified() {
            if let Some(entry) = self.lru.get_mut(&key) {
                entry.caching = response.caching;
                if let Some(modified) = response.modified {
                    entry.modified = Some(modified);
                }
                if let Some(etag) = &response.etag {
                    entry.etag = Some(etag.clone());
                }
            }
            return;
        }
        let entry = Entry {
            data: response.data().cloned(),
            etag: response.etag.clone(),
            modified: response.modified,
            caching: response.caching,
        };
        let size = entry.size(&key);
        self.lru.try_insert(key, entry, size);
    }
}

/// In-memory ambient cache for native builds without SQLite.
///
/// Stores network responses up to a byte limit, counted uncompressed, and
/// evicts the least recently used entries when full. Lookups run in order on
/// a serial task group of the pool. Unlike the SQLite cache, it has no file
/// and no offline regions.
pub struct MemoryCache {
    store: Arc<Mutex<Store>>,
    answers: TaskGroup,
}

impl MemoryCache {
    /// An empty cache limited to [`DEFAULT_MAX_CACHE_SIZE`] bytes, answering
    /// lookups on `pool`.
    #[must_use]
    pub fn new(pool: &Pool) -> Self {
        let store = Store { lru: Lru::with_budget(DEFAULT_MAX_CACHE_SIZE) };
        MemoryCache { store: Arc::new(Mutex::new(store)), answers: TaskGroup::serial(pool) }
    }

    /// Sets the byte limit and evicts down to it. 0 disables the cache.
    pub fn set_maximum_ambient_cache_size(&self, size: u64) {
        self.store.lock().lru.set_budget(size);
    }

    /// Marks every entry stale, so it is revalidated on next use.
    pub fn invalidate_ambient_cache(&self) {
        let now = now();
        for entry in self.store.lock().lru.values_mut() {
            entry.caching.expires = Some(entry.caching.expires.map_or(now, |expires| expires.min(now)));
        }
    }

    /// Removes every entry.
    pub fn clear_ambient_cache(&self) {
        self.store.lock().lru.clear();
    }
}

impl Cache for MemoryCache {
    fn put(&self, resource: &Resource, response: &Response) {
        if !is_storable(resource, response) {
            return;
        }
        let mut store = self.store.lock();
        if store.lru.budget() != 0 {
            store.put(CacheKey::of(resource), response);
        }
    }
}

impl FileSource for MemoryCache {
    /// Answers with the cached response, fresh or stale; the loader decides
    /// from its caching rules. A miss answers `NotFound`.
    fn load(&self, resource: &Resource, responder: Responder) {
        let (store, resource) = (Arc::clone(&self.store), resource.clone());
        self.answers.spawn(move || {
            if responder.is_cancelled() {
                return;
            }
            let copy = if resource.storage_policy == StoragePolicy::Volatile {
                None
            } else {
                let mut store = store.lock();
                if store.lru.budget() == 0 { None } else { store.get(&CacheKey::of(&resource)) }
            };
            // Send without holding the lock: the callback may `put` into
            // this cache.
            responder.send(copy.unwrap_or_else(|| Response::not_found("Not found in the ambient cache")));
        });
    }

    fn can_request(&self, resource: &Resource) -> bool {
        can_cache(resource)
    }
}

#[cfg(test)]
mod tests {
    use mln_style::crs::{CrsPoint, TileMatrixSet};

    use super::*;
    use crate::storage::resource::{Kind, LoadingMethod, TileAddressing};
    use crate::storage::response::Reason;
    use crate::storage::tests::answer;

    fn pool() -> Pool {
        Pool::new(1)
    }

    fn resource(url: &str) -> Resource {
        Resource::new(Kind::Unknown, url)
    }

    fn response(bytes: &[u8]) -> Response {
        Response::ok(Arc::new(bytes.to_vec()))
    }

    fn data(response: &Response) -> Option<&[u8]> {
        response.data().map(|d| d.as_slice())
    }

    #[test]
    fn a_stored_response_comes_back_with_its_metadata() {
        let cache = MemoryCache::new(&pool());
        let res = resource("https://example.com/a");
        let mut stored = response(b"hello");
        stored.etag = Some("\"v1\"".to_owned());
        stored.modified = Some(Timestamp::from_secs(1234));
        stored.caching = Caching { expires: Some(Timestamp::from_secs(5678)), must_revalidate: true };

        cache.put(&res, &stored);
        let got = answer(&cache, &res);

        assert_eq!(Some(b"hello".as_slice()), data(&got));
        assert_eq!(stored.etag, got.etag);
        assert_eq!(stored.modified, got.modified);
        assert_eq!(stored.caching, got.caching);
    }

    #[test]
    fn a_miss_and_volatile_lookup_return_not_found() {
        let cache = MemoryCache::new(&pool());
        let miss = answer(&cache, &resource("https://example.com/missing"));
        assert_eq!(Some(Reason::NotFound), miss.error_ref().map(|e| e.reason));

        let mut res = resource("https://example.com/a");
        cache.put(&res, &response(b"stored"));
        res.storage_policy = StoragePolicy::Volatile;
        let skipped = answer(&cache, &res);
        assert_eq!(Some(Reason::NotFound), skipped.error_ref().map(|e| e.reason));
    }

    #[test]
    fn volatile_errors_no_store_and_absent_tiles_are_not_stored() {
        let cache = MemoryCache::new(&pool());

        let mut volatile = resource("https://example.com/volatile");
        volatile.storage_policy = StoragePolicy::Volatile;
        cache.put(&volatile, &response(b"v"));
        volatile.storage_policy = StoragePolicy::Permanent;
        assert!(answer(&cache, &volatile).is_error());

        let err_res = resource("https://example.com/err");
        cache.put(&err_res, &Response::not_found("nope"));
        assert!(answer(&cache, &err_res).is_error());

        let ns_res = resource("https://example.com/ns");
        let mut ns = response(b"secret");
        ns.no_store = true;
        cache.put(&ns_res, &ns);
        assert!(answer(&cache, &ns_res).is_error());

        let absent_res = resource("https://example.com/absent");
        cache.put(&absent_res, &Response::absent_tile());
        assert!(answer(&cache, &absent_res).is_error());
    }

    #[test]
    fn evicts_least_recently_used_entry_when_over_budget() {
        let cache = MemoryCache::new(&pool());
        let a = resource("https://example.com/a");
        let b = resource("https://example.com/b");
        let c = resource("https://example.com/c");
        let one = CacheKey::of(&a).size() + 100 + ENTRY_OVERHEAD;
        cache.set_maximum_ambient_cache_size(one * 2);

        cache.put(&a, &response(&[1; 100]));
        cache.put(&b, &response(&[2; 100]));
        // Touch `a` so `b` becomes least recently used.
        assert_eq!(Some([1u8; 100].as_slice()), data(&answer(&cache, &a)));
        cache.put(&c, &response(&[3; 100]));

        assert_eq!(Some([1u8; 100].as_slice()), data(&answer(&cache, &a)));
        assert!(answer(&cache, &b).is_error());
        assert_eq!(Some([3u8; 100].as_slice()), data(&answer(&cache, &c)));
    }

    #[test]
    fn not_modified_refreshes_caching_and_validators_without_erasing_data() {
        let cache = MemoryCache::new(&pool());
        let res = resource("https://example.com/a");
        let mut stored = response(b"body");
        stored.etag = Some("\"v1\"".to_owned());
        stored.caching = Caching { expires: Some(Timestamp::from_secs(10)), must_revalidate: true };
        cache.put(&res, &stored);

        let mut renewal = Response::not_modified();
        renewal.etag = Some("\"v2\"".to_owned());
        renewal.modified = Some(Timestamp::from_secs(50));
        renewal.caching = Caching { expires: Some(Timestamp::from_secs(999)), must_revalidate: false };
        cache.put(&res, &renewal);

        let got = answer(&cache, &res);
        assert_eq!(Some(b"body".as_slice()), data(&got));
        assert_eq!(renewal.caching, got.caching);
        assert_eq!(Some("\"v2\""), got.etag.as_deref());
        assert_eq!(Some(Timestamp::from_secs(50)), got.modified);

        // A 304 for an uncached key never creates an entry.
        let missing = resource("https://example.com/unknown");
        cache.put(&missing, &renewal);
        assert!(answer(&cache, &missing).is_error());
    }

    #[test]
    fn invalidate_and_clear_update_stored_entries() {
        let cache = MemoryCache::new(&pool());
        let res = resource("https://example.com/a");
        let mut stored = response(b"body");
        stored.caching.expires = Some(Timestamp::from_secs(now().secs_since_epoch() + 3600));
        cache.put(&res, &stored);

        cache.invalidate_ambient_cache();
        let stale = answer(&cache, &res);
        assert!(stale.caching.expires.is_some_and(|e| e <= now()));

        cache.clear_ambient_cache();
        assert!(answer(&cache, &res).is_error());
    }

    #[test]
    fn a_zero_limit_disables_caching_and_evicts_existing_entries() {
        let cache = MemoryCache::new(&pool());
        let res = resource("https://example.com/a");
        cache.put(&res, &response(b"body"));
        cache.set_maximum_ambient_cache_size(0);
        assert!(answer(&cache, &res).is_error());

        cache.put(&res, &response(b"body"));
        assert!(answer(&cache, &res).is_error());
    }

    #[test]
    fn tiles_and_byte_ranges_have_distinct_keys() {
        let cache = MemoryCache::new(&pool());
        let tile = Resource::tile(
            "https://example.com/{z}/{x}/{y}.pbf",
            1.0,
            1,
            2,
            3,
            mln_style::tileset::Scheme::Xyz,
            TileFormat::Mvt,
            LoadingMethod::All,
        );
        let tile_2x = Resource::tile(
            "https://example.com/{z}/{x}/{y}{ratio}.pbf",
            2.0,
            1,
            2,
            3,
            mln_style::tileset::Scheme::Xyz,
            TileFormat::Mvt,
            LoadingMethod::All,
        );
        cache.put(&tile, &response(b"1x"));
        cache.put(&tile_2x, &response(b"2x"));
        assert_eq!(Some(b"1x".as_slice()), data(&answer(&cache, &tile)));
        assert_eq!(Some(b"2x".as_slice()), data(&answer(&cache, &tile_2x)));

        let mut r1 = resource("https://example.com/archive.pmtiles");
        r1.data_range = Some((0, 99));
        let mut r2 = resource("https://example.com/archive.pmtiles");
        r2.data_range = Some((100, 199));
        cache.put(&r1, &response(b"first"));
        cache.put(&r2, &response(b"second"));
        assert_eq!(Some(b"first".as_slice()), data(&answer(&cache, &r1)));
        assert_eq!(Some(b"second".as_slice()), data(&answer(&cache, &r2)));

        // Different negotiated formats and `{bbox}` projections stay separate.
        let mvt = Resource::tile(
            "https://example.com/{z}/{x}/{y}",
            1.0,
            0,
            0,
            0,
            mln_style::tileset::Scheme::Xyz,
            TileFormat::Mvt,
            LoadingMethod::All,
        );
        let mlt = Resource::tile(
            "https://example.com/{z}/{x}/{y}",
            1.0,
            0,
            0,
            0,
            mln_style::tileset::Scheme::Xyz,
            TileFormat::Mlt,
            LoadingMethod::All,
        );
        cache.put(&mvt, &response(b"mvt"));
        cache.put(&mlt, &response(b"mlt"));
        assert_eq!(Some(b"mvt".as_slice()), data(&answer(&cache, &mvt)));
        assert_eq!(Some(b"mlt".as_slice()), data(&answer(&cache, &mlt)));

        let bbox_in = |tile_matrix_set| {
            let addressing = TileAddressing { scheme: mln_style::tileset::Scheme::Xyz, tile_matrix_set };
            Resource::tile(
                "https://example.com/?bbox={bbox}",
                1.0,
                1,
                0,
                1,
                addressing,
                TileFormat::Image,
                LoadingMethod::All,
            )
        };
        let mercator = bbox_in(TileMatrixSet::WEB_MERCATOR);
        let identity = bbox_in(TileMatrixSet::new(CrsPoint::new(-90.0, 90.0), 180.0));
        cache.put(&mercator, &response(b"mercator"));
        cache.put(&identity, &response(b"identity"));
        assert_eq!(Some(b"mercator".as_slice()), data(&answer(&cache, &mercator)));
        assert_eq!(Some(b"identity".as_slice()), data(&answer(&cache, &identity)));
    }

    #[test]
    fn can_request_matches_sqlite_database_rules() {
        let cache = MemoryCache::new(&pool());
        assert!(cache.can_request(&resource("https://example.com/a")));
        assert!(!cache.can_request(&resource("asset://a")));
        assert!(!cache.can_request(&resource("file:///a")));
        let mut net_only = resource("https://example.com/a");
        net_only.loading_method = LoadingMethod::NetworkOnly;
        assert!(!cache.can_request(&net_only));
    }
}
