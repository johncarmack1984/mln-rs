//! Passive shared engine [`Context`]: registry, background thread pool, glyph
//! cache, font face engine, and lazily created file sources and cache database,
//! without an actor thread.

mod offline;
#[cfg(test)]
#[cfg(not(target_family = "wasm"))]
mod tests;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use mln_style::error::Error;
pub use offline::Offline;
#[cfg(target_family = "wasm")]
use parking_lot::Mutex;

use crate::Registry;
use crate::exec::pool::Pool;
use crate::resources::{CacheDatabaseOperation, ProviderFileSource, ResourceHooks, ResourceProvider, sanitize_headers};
#[cfg(has_cache_database)]
use crate::storage::DatabaseFileSource;
use crate::storage::network_status::{
    NetworkController, NetworkGuard, NetworkMode, NetworkStatus, Status as NetworkReachability,
};
use crate::storage::resource::Kind;
use crate::storage::resource_transform::{FinishedCallback, ResourceTransform, TransformResult};
use crate::storage::{FileSource, Loader, OnlineFileSource, ResourceOptions};
use crate::text::GlyphCache;
use crate::text::font_face_engine::FontFaceEngine;

/// Returns the process-wide [`NetworkMode`] used by contexts created without a
/// custom [`NetworkStatus`].
#[must_use]
pub fn network_mode() -> NetworkMode {
    NetworkController::global().mode()
}

/// Sets the process-wide [`NetworkMode`] used by contexts created without a
/// custom [`NetworkStatus`].
pub fn set_network_mode(mode: NetworkMode) {
    NetworkController::global().set_mode(mode);
}

/// Returns the current effective reachability of the process-wide network
/// controller.
#[must_use]
pub fn network_status() -> NetworkReachability {
    NetworkController::global().effective_status()
}

/// Where a [`Context`] keeps its assets and cache, and the network status its
/// requests follow.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ContextOptions {
    /// The directory that `asset://` URLs load from. `None` uses the working
    /// directory, or on Android the app's assets, which
    /// `mln_engine::storage::android::init` gives the library.
    pub asset_path: Option<PathBuf>,
    /// The cache database file, which holds the ambient cache and the offline
    /// regions. Its directory must be writable. `None` keeps the cache in
    /// memory.
    pub cache_path: Option<PathBuf>,
    /// The network status that the context's network requests follow. `None`
    /// uses the process-wide [`NetworkController::global`] status, which by
    /// default follows OS network reachability once the context first loads
    /// a resource, and until it drops.
    pub network_status: Option<Arc<NetworkStatus>>,
    /// The `User-Agent` header of the context's HTTP requests outside the
    /// browser, when the resource transform doesn't set its own. `None` uses the
    /// library's default.
    pub user_agent: Option<String>,
    /// In the browser, where the browser's fetch looks for a response that
    /// the host fetched ahead before it fetches a whole resource:
    /// `take(url)` returns a promise of the `Response` fetched for exactly
    /// `url`, at most once for each, or undefined. A promise that rejects
    /// is fetched again. `None` fetches every resource.
    #[cfg(target_family = "wasm")]
    pub fetch_preloads: Option<js_sys::Function>,
}

/// Shared, passive state that maps created from it share: the style/layer
/// registry, background worker pool, glyph cache, font face engine, and lazily
/// initialized file sources and cache database.
///
/// Unlike an actor runtime, `Context` owns no event-loop thread; it is a
/// cheap-to-clone `Send + Sync` handle (`Arc`) whose file sources and cache
/// database spin up only when first used and shut down cleanly when the last
/// handle (and last map holding it) drops.
#[derive(Clone)]
pub struct Context {
    inner: Arc<ContextInner>,
}

impl std::fmt::Debug for Context {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Context").finish_non_exhaustive()
    }
}

struct ContextInner {
    registry: Arc<Registry>,
    pool: Pool,
    owns_pool: bool,
    glyph_cache: Arc<GlyphCache>,
    font_face_engine: Arc<dyn FontFaceEngine>,
    resource_options: ResourceOptions,
    network_status: Arc<NetworkStatus>,
    /// Whether `network_status` is the global controller's, which the context
    /// holds a guard on once it first needs the network.
    follows_global_network: bool,
    network_guard: OnceLock<NetworkGuard>,
    #[cfg(not(target_family = "wasm"))]
    user_agent: Option<String>,
    #[cfg(target_family = "wasm")]
    web_state: wasm_state::WebContextEntry,
    hooks: Arc<ResourceHooks>,
    #[cfg(target_family = "wasm")]
    web_plugins: Mutex<crate::web::tile_workers::WebPluginsHandle>,
    tile_worker_instances: AtomicUsize,
    online: OnceLock<Arc<OnlineFileSource>>,
    network: OnceLock<Arc<dyn FileSource>>,
    #[cfg(has_cache_database)]
    database: OnceLock<Arc<DatabaseFileSource>>,
    #[cfg(has_memory_cache)]
    memory_cache: OnceLock<Arc<crate::storage::MemoryCache>>,
    loader: OnceLock<Arc<dyn FileSource>>,
}

impl Drop for ContextInner {
    fn drop(&mut self) {
        #[cfg(has_cache_database)]
        if let Some(database) = self.database.get() {
            database.shut_down();
        }
        if let Some(online) = self.online.get() {
            online.shut_down();
        }
        if self.owns_pool {
            self.pool.shut_down();
        }
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Context>();
};

/// On single-threaded `wasm32`, keeps `!Send` browser values (`fetch_preloads`
/// and the pump's `PoolGuard`) in a thread-local table keyed by a `Send + Sync`
/// drop guard so [`Context`] stays `Send + Sync`.
#[cfg(target_family = "wasm")]
mod wasm_state {
    use mln_style::hash::HashMap;

    use crate::web::pump::PoolGuard;

    struct Stored {
        fetch_preloads: Option<js_sys::Function>,
        _pool_guard: Option<PoolGuard>,
    }

    #[derive(Default)]
    struct Table {
        next_id: u64,
        entries: HashMap<u64, Stored>,
    }

    thread_local! {
        #[expect(clippy::disallowed_types, reason = "thread-local !Send browser context state on single-threaded wasm32")]
        static TABLE: std::cell::RefCell<Table> = std::cell::RefCell::default();
    }

    pub(super) struct WebContextEntry {
        id: Option<u64>,
    }

    impl WebContextEntry {
        pub(super) fn new(fetch_preloads: Option<js_sys::Function>, pool_guard: Option<PoolGuard>) -> Self {
            if fetch_preloads.is_none() && pool_guard.is_none() {
                return WebContextEntry { id: None };
            }
            let id = TABLE
                .try_with(|table| {
                    let mut table = table.borrow_mut();
                    let id = table.next_id;
                    table.next_id += 1;
                    table.entries.insert(id, Stored { fetch_preloads, _pool_guard: pool_guard });
                    id
                })
                .ok();
            WebContextEntry { id }
        }

        pub(super) fn fetch_preloads(&self) -> Option<js_sys::Function> {
            let id = self.id?;
            TABLE
                .try_with(|table| table.borrow().entries.get(&id).and_then(|s| s.fetch_preloads.clone()))
                .ok()
                .flatten()
        }
    }

    impl Drop for WebContextEntry {
        fn drop(&mut self) {
            if let Some(id) = self.id {
                let _ = TABLE.try_with(|table| table.borrow_mut().entries.remove(&id));
            }
        }
    }
}

/// The most worker threads of a context's default pool.
#[cfg(not(target_family = "wasm"))]
const POOL_THREADS: usize = 4;

#[cfg(not(target_family = "wasm"))]
fn default_font_face_engine() -> Arc<dyn FontFaceEngine> {
    crate::text::font_face_engine::default_engine()
}

#[cfg(target_family = "wasm")]
fn default_font_face_engine() -> Arc<dyn FontFaceEngine> {
    Arc::new(crate::web::shaper::ShaperModuleEngine)
}

/// The error of a call that needs the cache database on a build without one.
#[cfg(not(has_cache_database))]
pub(super) fn no_database() -> Error {
    Error::unsupported(if cfg!(target_family = "wasm") {
        "the browser build has no cache database: the browser caches the requests"
    } else {
        "mln-rs was built without its `sqlite-cache` feature, so it has no cache database"
    })
}

fn build_resource_options(options: &ContextOptions) -> Result<ResourceOptions, Error> {
    let mut resource_options = ResourceOptions::default();
    if let Some(asset_path) = &options.asset_path {
        resource_options.asset_path = utf8(asset_path, "asset path")?.to_owned();
    }
    #[cfg(target_os = "android")]
    if options.asset_path.is_none() {
        resource_options.asset_path = crate::storage::android::APP_ASSETS.to_owned();
    }
    #[cfg(not(has_cache_database))]
    if options.cache_path.is_some() {
        return Err(no_database());
    }
    if let Some(cache_path) = &options.cache_path {
        let path = utf8(cache_path, "cache path")?;
        std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(cache_path)
            .map_err(|error| Error::invalid_argument(format!("can't open the cache database {path}: {error}")))?;
        #[cfg(not(target_family = "wasm"))]
        if let Some(parent) = cache_path
            .canonicalize()
            .ok()
            .and_then(|resolved| resolved.parent().map(Path::to_path_buf))
            .or_else(|| cache_path.parent().filter(|p| !p.as_os_str().is_empty()).map(Path::to_path_buf))
        {
            mln_gfx::disk_cache::set_fallback_directory(Some(parent.join("mln-rs-gpu")));
        }
        resource_options.cache_path = path.to_owned();
    }
    Ok(resource_options)
}

fn utf8<'a>(path: &'a Path, what: &str) -> Result<&'a str, Error> {
    path.to_str().ok_or_else(|| Error::invalid_argument(format!("the {what} {} isn't UTF-8", path.display())))
}

impl Context {
    /// Creates a passive [`Context`] whose maps parse, lay out, and render with
    /// `registry`.
    ///
    /// Fails with [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind)
    /// when `cache_path` cannot be opened or created, when `asset_path` or
    /// `cache_path` is not UTF-8, or when `user_agent` is not a valid HTTP
    /// `User-Agent` header value; fails with
    /// [`ErrorKind::Unsupported`](mln_style::error::ErrorKind) when
    /// `cache_path` is set on a build without `sqlite-cache`.
    pub fn with_registry(options: &ContextOptions, registry: Arc<Registry>) -> Result<Self, Error> {
        Self::build(
            options,
            registry,
            #[cfg(target_family = "wasm")]
            crate::web::tile_workers::WebPluginsHandle::default(),
        )
    }

    /// Creates a passive [`Context`] as [`with_registry`](Self::with_registry)
    /// does, configuring browser tile workers according to `plan`.
    #[cfg(target_family = "wasm")]
    pub fn with_registry_and_web_worker_plan(
        options: &ContextOptions,
        registry: Arc<Registry>,
        plan: crate::web::WebWorkerRegistryPlan,
    ) -> Result<Self, Error> {
        Self::build(options, registry, crate::web::tile_workers::WebPluginsHandle::from_plan(plan))
    }

    fn build(
        options: &ContextOptions,
        registry: Arc<Registry>,
        #[cfg(target_family = "wasm")] web_plugins: crate::web::tile_workers::WebPluginsHandle,
    ) -> Result<Self, Error> {
        let resource_options = build_resource_options(options)?;
        if let Some(user_agent) = &options.user_agent {
            OnlineFileSource::validate_user_agent(user_agent)?;
        }
        let (network_status, follows_global_network) = match &options.network_status {
            Some(status) => (Arc::clone(status), false),
            None => (Arc::clone(NetworkController::global().status()), true),
        };
        #[cfg(not(target_family = "wasm"))]
        let pool = Pool::new(POOL_THREADS);
        #[cfg(target_family = "wasm")]
        let (pool, web_state) = {
            let pool = Pool::local();
            pool.set_waker(Some(crate::web::pump::waker()));
            let guard = crate::web::pump::add_pool(pool.clone());
            (pool, wasm_state::WebContextEntry::new(options.fetch_preloads.clone(), Some(guard)))
        };
        Ok(Context {
            inner: Arc::new(ContextInner {
                registry,
                pool,
                owns_pool: true,
                glyph_cache: Arc::default(),
                font_face_engine: default_font_face_engine(),
                resource_options,
                network_status,
                follows_global_network,
                network_guard: OnceLock::new(),
                #[cfg(not(target_family = "wasm"))]
                user_agent: options.user_agent.clone(),
                #[cfg(target_family = "wasm")]
                web_state,
                hooks: Arc::new(ResourceHooks::default()),
                #[cfg(target_family = "wasm")]
                web_plugins: Mutex::new(web_plugins),
                tile_worker_instances: AtomicUsize::new(0),
                online: OnceLock::new(),
                network: OnceLock::new(),
                #[cfg(has_cache_database)]
                database: OnceLock::new(),
                #[cfg(has_memory_cache)]
                memory_cache: OnceLock::new(),
                loader: OnceLock::new(),
            }),
        })
    }

    /// Creates a passive [`Context`] backed by a caller-supplied [`Pool`] and
    /// [`FileSource`].
    ///
    /// Useful for deterministic tests, benchmarks, and render tests: does not
    /// touch the process-wide OS network monitor, and dropping the context does
    /// not shut down the caller's pool.
    #[must_use]
    pub fn with_pool_and_file_source(registry: Arc<Registry>, pool: Pool, file_source: Arc<dyn FileSource>) -> Self {
        Context {
            inner: Arc::new(ContextInner {
                registry,
                pool,
                owns_pool: false,
                glyph_cache: Arc::default(),
                font_face_engine: default_font_face_engine(),
                resource_options: ResourceOptions::default(),
                network_status: Arc::new(NetworkStatus::default()),
                follows_global_network: false,
                network_guard: OnceLock::new(),
                #[cfg(not(target_family = "wasm"))]
                user_agent: None,
                #[cfg(target_family = "wasm")]
                web_state: wasm_state::WebContextEntry::new(None, None),
                hooks: Arc::new(ResourceHooks::default()),
                #[cfg(target_family = "wasm")]
                web_plugins: Mutex::new(crate::web::tile_workers::WebPluginsHandle::default()),
                tile_worker_instances: AtomicUsize::new(0),
                online: OnceLock::new(),
                network: OnceLock::new(),
                #[cfg(has_cache_database)]
                database: OnceLock::new(),
                #[cfg(has_memory_cache)]
                memory_cache: OnceLock::new(),
                loader: OnceLock::from(file_source),
            }),
        }
    }

    /// The style, layer, source, and projection registry shared by maps of this
    /// context.
    #[must_use]
    pub fn registry(&self) -> &Arc<Registry> {
        &self.inner.registry
    }

    /// The background worker pool shared by maps and renderers of this context.
    #[must_use]
    pub fn pool(&self) -> &Pool {
        &self.inner.pool
    }

    /// The parsed glyph cache shared by renderers of this context.
    #[must_use]
    pub fn glyph_cache(&self) -> &Arc<GlyphCache> {
        &self.inner.glyph_cache
    }

    /// The font face engine shared by renderers of this context.
    #[must_use]
    pub fn font_face_engine(&self) -> &Arc<dyn FontFaceEngine> {
        &self.inner.font_face_engine
    }

    /// The composite [`FileSource`] that maps of this context load resources
    /// through, initialized on first use.
    #[must_use]
    pub fn file_source(&self) -> Arc<dyn FileSource> {
        Arc::clone(self.loader())
    }

    /// Creates a single-owner [`Map`](crate::Map) sharing this context.
    ///
    /// Fails with [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind)
    /// for an empty size, a pixel ratio that is not finite and positive, or
    /// invalid `fallback_font_faces` JSON.
    #[expect(clippy::needless_pass_by_value, reason = "matches MapOptions ownership convention for map constructors")]
    pub fn create_map(&self, options: crate::MapOptions) -> Result<crate::Map, Error> {
        crate::Map::with_context(self.clone(), &options)
    }

    /// Serves network requests that `provider` handles through it, and the rest
    /// as usual. Replaces any previous provider, dropping the replaced one
    /// outside internal locks.
    pub fn set_resource_provider(&self, provider: impl ResourceProvider + 'static) {
        let previous = self.inner.hooks.set_provider(Some(Box::new(provider)));
        drop(previous);
    }

    /// Removes the custom resource provider so the library loads every request
    /// itself.
    pub fn clear_resource_provider(&self) {
        let previous = self.inner.hooks.set_provider(None);
        drop(previous);
    }

    /// Changes network requests before each attempt to send them: `transform`
    /// answers with the URL to load instead and the HTTP headers to add,
    /// without the names the library manages, or fails the request. Replaces
    /// any previous transform.
    pub fn set_resource_transform(&self, transform: impl Fn(Kind, &str, FinishedCallback) + Send + Sync + 'static) {
        let transform: ResourceTransform = Arc::new(move |kind: Kind, url: &str, finished: FinishedCallback| {
            let sanitized = move |result: TransformResult| {
                finished(result.map(|mut transformed| {
                    transformed.headers = sanitize_headers(transformed.headers);
                    transformed
                }));
            };
            transform(kind, url, Box::new(sanitized));
        });
        self.replace_resource_transform(Some(transform));
    }

    /// Stops changing network requests.
    pub fn clear_resource_transform(&self) {
        self.replace_resource_transform(None);
    }

    fn replace_resource_transform(&self, transform: Option<ResourceTransform>) {
        let online = self.online();
        let previous = {
            let mut slot = self.inner.hooks.transform.write();
            online.set_resource_transform(transform.clone());
            std::mem::replace(&mut *slot, transform)
        };
        drop(previous);
    }

    pub(crate) fn resource_transform(&self) -> Option<ResourceTransform> {
        self.inner.hooks.transform.read().clone()
    }

    /// Runs a maintenance action on the ambient cache or cache database.
    ///
    /// Fails with [`ErrorKind::Unsupported`](mln_style::error::ErrorKind) when
    /// there is no cache (in the browser, or natively with neither
    /// `sqlite-cache` nor `memory-cache`).
    #[cfg_attr(
        not(any(has_cache_database, has_memory_cache)),
        expect(clippy::unused_self, reason = "uses self when a cache is enabled")
    )]
    #[cfg_attr(
        has_memory_cache,
        expect(clippy::unnecessary_wraps, reason = "returns Result for sqlite-cache and no-cache builds")
    )]
    pub fn run_cache_database_operation(&self, operation: CacheDatabaseOperation) -> Result<(), Error> {
        #[cfg(has_cache_database)]
        {
            let database = self.database();
            offline::await_db(database, |reply| database.maintain(operation, reply))
        }
        #[cfg(has_memory_cache)]
        {
            let cache = self.memory_cache();
            match operation {
                CacheDatabaseOperation::Clear | CacheDatabaseOperation::Reset => cache.clear_ambient_cache(),
                CacheDatabaseOperation::Invalidate => cache.invalidate_ambient_cache(),
                CacheDatabaseOperation::Pack => {}
            }
            Ok(())
        }
        #[cfg(not(any(has_cache_database, has_memory_cache)))]
        {
            let _ = operation;
            Err(no_database())
        }
    }

    /// Limits the ambient cache to `size` bytes.
    ///
    /// Fails with [`ErrorKind::Unsupported`](mln_style::error::ErrorKind) when
    /// there is no cache.
    #[cfg_attr(
        not(any(has_cache_database, has_memory_cache)),
        expect(clippy::unused_self, reason = "uses self when a cache is enabled")
    )]
    #[cfg_attr(
        has_memory_cache,
        expect(clippy::unnecessary_wraps, reason = "returns Result for sqlite-cache and no-cache builds")
    )]
    pub fn set_maximum_ambient_cache_size(&self, size: u64) -> Result<(), Error> {
        #[cfg(has_cache_database)]
        {
            let database = self.database();
            offline::await_db(database, |reply| database.set_maximum_ambient_cache_size(size, reply))
        }
        #[cfg(has_memory_cache)]
        {
            self.memory_cache().set_maximum_ambient_cache_size(size);
            Ok(())
        }
        #[cfg(not(any(has_cache_database, has_memory_cache)))]
        {
            let _ = size;
            Err(no_database())
        }
    }

    /// Direct synchronous handle to the offline regions in this context's cache
    /// database.
    ///
    /// Fails with [`ErrorKind::Unsupported`](mln_style::error::ErrorKind) on
    /// builds without `sqlite-cache` or in the browser.
    #[cfg_attr(
        has_cache_database,
        expect(clippy::unnecessary_wraps, reason = "returns Unsupported on builds without sqlite-cache")
    )]
    #[cfg_attr(
        not(has_cache_database),
        expect(clippy::unused_self, reason = "borrows the database on builds with sqlite-cache")
    )]
    pub fn offline(&self) -> Result<Offline<'_>, Error> {
        #[cfg(has_cache_database)]
        {
            Ok(Offline::new(self.database()))
        }
        #[cfg(not(has_cache_database))]
        {
            Err(no_database())
        }
    }

    /// Configures how many worker instances behind the worker codec newly
    /// attached renderers run tile jobs in (`0` uses the context's [`Pool`]).
    #[cfg(any(test, feature = "testing"))]
    #[doc(hidden)]
    pub fn set_tile_worker_instances(&self, count: usize) {
        self.inner.tile_worker_instances.store(count, Ordering::SeqCst);
    }

    /// The cache database backing this context, for asynchronous FFI callers
    /// that submit database operations without blocking a runtime queue.
    #[cfg(has_cache_database)]
    #[doc(hidden)]
    #[must_use]
    pub fn cache_database(&self) -> &Arc<DatabaseFileSource> {
        self.database()
    }

    pub(crate) fn tile_worker_instances(&self) -> usize {
        self.inner.tile_worker_instances.load(Ordering::SeqCst)
    }

    /// Builds a [`RendererFactory`](crate::target::RendererFactory) carrying
    /// this context's shared caches, registry, pool, and tile-worker settings.
    #[doc(hidden)]
    #[must_use]
    pub fn renderer_factory(
        &self,
        local_glyphs: crate::text::local_fonts::LocalGlyphs,
    ) -> crate::target::RendererFactory {
        crate::target::RendererFactory {
            glyph_cache: Arc::clone(&self.inner.glyph_cache),
            font_face_engine: Arc::clone(&self.inner.font_face_engine),
            registry: Arc::clone(&self.inner.registry),
            local_glyphs,
            text_language: None,
            pool: self.inner.pool.clone(),
            tile_worker_instances: self.tile_worker_instances(),
            #[cfg(target_family = "wasm")]
            web_plugins: self.web_plugins(),
        }
    }

    /// The browser tile-worker plugin replay plan handle for maps of this
    /// context.
    #[cfg(target_family = "wasm")]
    #[doc(hidden)]
    #[must_use]
    pub fn web_plugins(&self) -> crate::web::tile_workers::WebPluginsHandle {
        self.inner.web_plugins.lock().clone()
    }

    /// Replaces the browser tile-worker plugin replay plan handle used by newly
    /// attached renderers.
    #[cfg(target_family = "wasm")]
    #[doc(hidden)]
    pub fn set_web_plugins(&self, plugins: crate::web::tile_workers::WebPluginsHandle) {
        *self.inner.web_plugins.lock() = plugins;
    }

    fn loader(&self) -> &Arc<dyn FileSource> {
        self.inner.loader.get_or_init(|| {
            let builder = Loader::builder(&self.inner.pool)
                .asset_path(&self.inner.resource_options.asset_path)
                .network(Arc::clone(self.network()));
            #[cfg(has_cache_database)]
            let builder = builder.database(Arc::<DatabaseFileSource>::clone(self.database()));
            #[cfg(has_memory_cache)]
            let builder = builder.database(Arc::<crate::storage::MemoryCache>::clone(self.memory_cache()));
            Arc::new(builder.build())
        })
    }

    fn online(&self) -> &Arc<OnlineFileSource> {
        self.inner.online.get_or_init(|| {
            if self.inner.follows_global_network {
                self.inner.network_guard.get_or_init(|| NetworkController::global().acquire());
            }
            #[cfg(not(target_family = "wasm"))]
            let online = match &self.inner.user_agent {
                Some(user_agent) => {
                    // Validated in `Context::build`.
                    OnlineFileSource::with_user_agent(Arc::clone(&self.inner.network_status), user_agent)
                        .unwrap_or_else(|_| OnlineFileSource::new(Arc::clone(&self.inner.network_status)))
                }
                None => OnlineFileSource::new(Arc::clone(&self.inner.network_status)),
            };
            #[cfg(target_family = "wasm")]
            let online =
                crate::web::online(Arc::clone(&self.inner.network_status), self.inner.web_state.fetch_preloads());
            Arc::new(online)
        })
    }

    fn network(&self) -> &Arc<dyn FileSource> {
        self.inner
            .network
            .get_or_init(|| Arc::new(ProviderFileSource::new(Arc::clone(self.online()), Arc::clone(&self.inner.hooks))))
    }

    #[cfg(has_cache_database)]
    fn database(&self) -> &Arc<DatabaseFileSource> {
        self.inner.database.get_or_init(|| {
            Arc::new(DatabaseFileSource::with_offline(
                &self.inner.resource_options.cache_path,
                Some(Arc::clone(self.network())),
                Arc::clone(&self.inner.registry),
            ))
        })
    }

    #[cfg(has_memory_cache)]
    fn memory_cache(&self) -> &Arc<crate::storage::MemoryCache> {
        self.inner.memory_cache.get_or_init(|| Arc::new(crate::storage::MemoryCache::new(&self.inner.pool)))
    }
}
