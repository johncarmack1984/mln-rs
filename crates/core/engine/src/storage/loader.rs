use std::sync::Arc;

use parking_lot::Mutex;

use crate::exec::pool::Pool;
#[cfg(not(target_family = "wasm"))]
use crate::storage::asset_file_source::AssetFileSource;
use crate::storage::cache_policy;
#[cfg(has_ambient_cache)]
use crate::storage::cache_policy::CacheDecision;
#[cfg(has_ambient_cache)]
use crate::storage::chrono::now;
#[cfg(has_cache_database)]
use crate::storage::database_file_source::DatabaseFileSource;
#[cfg(has_ambient_cache)]
use crate::storage::file_source::Cache;
use crate::storage::file_source::FileSource;
#[cfg(not(target_family = "wasm"))]
use crate::storage::local_file_source::LocalFileSource;
#[cfg(has_cache_database)]
use crate::storage::mbtiles_file_source::MBTilesFileSource;
#[cfg(has_memory_cache)]
use crate::storage::memory_cache::MemoryCache;
#[cfg(not(target_family = "wasm"))]
use crate::storage::network_status::NetworkStatus;
#[cfg(not(target_family = "wasm"))]
use crate::storage::online_file_source::OnlineFileSource;
#[cfg(feature = "pmtiles")]
use crate::storage::pmtiles_file_source::PMTilesFileSource;
use crate::storage::request::{Request, Responder};
use crate::storage::resource::Resource;
#[cfg(has_ambient_cache)]
use crate::storage::resource::{LoadingMethod, Priority};
#[cfg(not(target_family = "wasm"))]
use crate::storage::resource_options::ResourceOptions;
use crate::storage::response::{Reason, ResourceError, Response};

/// The file sources a [`Loader`] picks from.
#[derive(Clone)]
struct Sources {
    #[cfg(not(target_family = "wasm"))]
    asset: Arc<dyn FileSource>,
    #[cfg(not(target_family = "wasm"))]
    local: Arc<dyn FileSource>,
    #[cfg(has_cache_database)]
    mbtiles: Arc<dyn FileSource>,
    pmtiles: Option<Arc<dyn FileSource>>,
    #[cfg(has_ambient_cache)]
    database: Option<Arc<dyn Cache>>,
    network: Option<Arc<dyn FileSource>>,
}

/// A request's sub-request in flight, which goes when the request is
/// cancelled.
type Task = Arc<Mutex<Option<Request>>>;

impl Sources {
    /// The first of the local file sources that loads `resource`.
    fn local_for(&self, resource: &Resource) -> Option<&Arc<dyn FileSource>> {
        #[cfg(not(target_family = "wasm"))]
        let asset = Some(&self.asset);
        #[cfg(target_family = "wasm")]
        let asset = None;
        #[cfg(not(target_family = "wasm"))]
        let local = Some(&self.local);
        #[cfg(target_family = "wasm")]
        let local = None;
        #[cfg(has_cache_database)]
        let mbtiles = Some(&self.mbtiles);
        #[cfg(not(has_cache_database))]
        let mbtiles = None;
        [asset, mbtiles, self.pmtiles.as_ref(), local].into_iter().flatten().find(|source| source.can_request(resource))
    }

    #[cfg(has_ambient_cache)]
    fn database_for(&self, resource: &Resource) -> Option<&Arc<dyn Cache>> {
        self.database.as_ref().filter(|database| database.can_request(resource))
    }

    fn network_for(&self, resource: &Resource) -> Option<&Arc<dyn FileSource>> {
        self.network.as_ref().filter(|network| network.can_request(resource))
    }

    /// Requests `res` from the network for `resource`'s requester. When a
    /// cache or a withheld prior copy is involved, intercepts network answers
    /// with a single evolving [`Prior`]: stores raw responses (including
    /// genuine 304s with merged validators) in the cache, consumes any
    /// withheld body once to deliver on 304, and advances prior metadata on
    /// every non-error response. Returns `false` if no network source handles
    /// `resource`.
    fn request_from_network(
        self: &Arc<Self>,
        resource: &Resource,
        res: &Resource,
        task: Option<&Task>,
        responder: Responder,
    ) -> bool {
        let Some(network) = self.network_for(resource) else {
            return false;
        };
        #[cfg(has_ambient_cache)]
        let has_database = self.database.is_some();
        #[cfg(not(has_ambient_cache))]
        let has_database = false;
        let needs_intercept = has_database || res.prior.as_ref().is_some_and(|p| p.withheld.is_some());
        if !needs_intercept {
            network.load(res, responder);
            return true;
        }
        let task = if let Some(task) = task {
            Arc::clone(task)
        } else {
            let task: Task = Arc::default();
            let cancelled = Arc::clone(&task);
            responder.on_cancel(move || drop(cancelled.lock().take()));
            task
        };
        let sources = Arc::downgrade(self);
        let mut prior = res.prior.clone();
        #[cfg(has_ambient_cache)]
        let stored = resource.clone();
        let (request, network_responder) = Request::new(move |response: Response| {
            if response.is_error() {
                responder.send(response);
                return;
            }
            let merged = cache_policy::merge_not_modified_validators(prior.as_ref(), response);
            #[cfg(has_ambient_cache)]
            if let Some(sources) = sources.upgrade()
                && let Some(database) = &sources.database
            {
                database.put(&stored, &merged);
            }
            #[cfg(not(has_ambient_cache))]
            let _ = &sources;
            let response = cache_policy::resolve_network_response(&mut prior, merged);
            responder.send(response);
        });
        let previous = task.lock().replace(request);
        drop(previous);
        network.load(res, network_responder);
        true
    }

    /// Loads `resource` from the cache, then from the network. A usable
    /// cached copy goes to the requester at once, and the network revalidates
    /// it at low priority once it is stale. A copy that must revalidate first
    /// waits for the network, and the requester gets it on a 304.
    #[cfg(has_ambient_cache)]
    fn request_cached(self: &Arc<Self>, database: &dyn Cache, resource: &Resource, responder: Responder) {
        let task: Task = Arc::default();
        let cancelled = Arc::clone(&task);
        responder.on_cancel(move || drop(cancelled.lock().take()));

        let (sources, resource_copy, chain) = (Arc::downgrade(self), resource.clone(), Arc::clone(&task));
        let (request, database_responder) = Request::new(move |response: Response| {
            let Some(sources) = sources.upgrade() else { return };
            let mut res = resource_copy.clone();
            let delivered = match cache_policy::evaluate_cached(response, now()) {
                CacheDecision::UseAndRevalidate { response, prior } => {
                    res.prior = Some(prior);
                    res.set_priority(Priority::Low);
                    responder.send(response);
                    true
                }
                CacheDecision::WithholdAndRevalidate { prior } => {
                    res.prior = Some(prior);
                    false
                }
                CacheDecision::Miss => false,
            };

            if responder.is_cancelled() {
                return;
            }
            if !sources.request_from_network(&resource_copy, &res, Some(&chain), responder.clone()) && !delivered {
                responder.send(Response::not_found("Not found in offline database"));
            }
        });
        *task.lock() = Some(request);
        database.load(resource, database_responder);
    }
}

/// The resource loader: one file source over the asset, file, MBTiles and
/// PMTiles file sources, and the cache database and network, if it has them.
///
/// A request goes to the first local file source that loads its URL.
/// Failing that, it goes to the database, and on to the network unless it's
/// cache-only: the network revalidates a cached copy as its caching rules
/// say, the database stores raw network responses (including 304 renewals),
/// and `Loader` resolves any withheld [`Prior::withheld`](crate::storage::Prior::withheld)
/// copy once on a 304 before delivering to the requester. A cache-only request
/// gets the stored copy whatever its freshness; its caching rules say how it
/// may be used.
pub struct Loader {
    sources: Arc<Sources>,
}

impl Loader {
    /// A loader for `options`: assets from its asset path, a cache database
    /// at its cache path (with the `sqlite-cache` feature; with only the
    /// `memory-cache` feature, a `MemoryCache`, which has no path), and
    /// an [`OnlineFileSource`] for the network, with a [`NetworkStatus`] of
    /// its own, which stays online. It reads files and archives on `pool`.
    #[cfg(not(target_family = "wasm"))]
    #[must_use]
    pub fn new(options: &ResourceOptions, pool: &Pool) -> Loader {
        let network: Arc<dyn FileSource> = Arc::new(OnlineFileSource::new(Arc::new(NetworkStatus::new())));
        let builder = Loader::builder(pool).asset_path(&options.asset_path).network(network);
        #[cfg(has_cache_database)]
        let builder = builder.database(Arc::new(DatabaseFileSource::new(&options.cache_path)));
        #[cfg(has_memory_cache)]
        let builder = builder.database(Arc::new(MemoryCache::new(pool)));
        builder.build()
    }

    /// A builder for a loader with neither a database nor a network, which
    /// reads files and archives on `pool`.
    pub fn builder(pool: &Pool) -> LoaderBuilder {
        LoaderBuilder {
            asset_path: ".".to_owned(),
            #[cfg(has_ambient_cache)]
            database: None,
            network: None,
            pool: pool.clone(),
        }
    }
}

/// Builds a [`Loader`] from the file sources it's given.
#[must_use]
pub struct LoaderBuilder {
    asset_path: String,
    #[cfg(has_ambient_cache)]
    database: Option<Arc<dyn Cache>>,
    network: Option<Arc<dyn FileSource>>,
    pool: Pool,
}

impl LoaderBuilder {
    /// Loads `asset://` URLs from the directory `path`, rather than the
    /// working directory.
    pub fn asset_path(mut self, path: &str) -> Self {
        path.clone_into(&mut self.asset_path);
        self
    }

    /// Caches responses in `database`, and answers cache-only requests from
    /// it.
    #[cfg(has_ambient_cache)]
    pub fn database(mut self, database: Arc<dyn Cache>) -> Self {
        self.database = Some(database);
        self
    }

    /// Loads the requests that no local file source loads through `network`.
    pub fn network(mut self, network: Arc<dyn FileSource>) -> Self {
        self.network = Some(network);
        self
    }

    #[must_use]
    pub fn build(self) -> Loader {
        let pool = self.pool;
        #[cfg(target_family = "wasm")]
        let _ = &self.asset_path;
        let mut sources = Sources {
            #[cfg(not(target_family = "wasm"))]
            asset: Arc::new(AssetFileSource::new(&self.asset_path, pool.clone())),
            #[cfg(not(target_family = "wasm"))]
            local: Arc::new(LocalFileSource::new(pool.clone())),
            #[cfg(has_cache_database)]
            mbtiles: Arc::new(MBTilesFileSource::new(pool.clone())),
            pmtiles: None,
            #[cfg(has_ambient_cache)]
            database: self.database,
            network: self.network,
        };
        #[cfg(feature = "pmtiles")]
        {
            // PMTiles archives load through the same file sources, but a PMTiles
            // archive inside another isn't one.
            let archives: Arc<dyn FileSource> = Arc::new(Loader { sources: Arc::new(sources.clone()) });
            sources.pmtiles = Some(Arc::new(PMTilesFileSource::new(archives, pool)));
        }
        #[cfg(not(feature = "pmtiles"))]
        let _ = (&mut sources, pool);
        Loader { sources: Arc::new(sources) }
    }
}

impl FileSource for Loader {
    fn supports_cache_only(&self) -> bool {
        #[cfg(has_ambient_cache)]
        {
            self.sources.database.is_some()
        }
        #[cfg(not(has_ambient_cache))]
        {
            false
        }
    }

    fn load(&self, resource: &Resource, responder: Responder) {
        let sources = &self.sources;
        if let Some(local) = sources.local_for(resource) {
            local.load(resource, responder);
            return;
        }
        #[cfg(has_ambient_cache)]
        if let Some(database) = sources.database_for(resource) {
            if resource.loading_method == LoadingMethod::CacheOnly {
                database.load(resource, responder);
            } else {
                sources.request_cached(&**database, resource, responder);
            }
            return;
        }
        if !sources.request_from_network(resource, resource, None, responder.clone()) {
            responder.send(Response::error(ResourceError::new(Reason::Other, "Unsupported resource request.")));
        }
    }

    fn can_request(&self, resource: &Resource) -> bool {
        let local_or_network =
            self.sources.local_for(resource).is_some() || self.sources.network_for(resource).is_some();
        #[cfg(has_ambient_cache)]
        {
            local_or_network || self.sources.database_for(resource).is_some()
        }
        #[cfg(not(has_ambient_cache))]
        {
            local_or_network
        }
    }
}
