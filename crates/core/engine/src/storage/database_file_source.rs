// The database runs on a worker thread of its own ("DatabaseFileSource"),
// which owns it and runs the tasks of its queue: requests and operations
// reach the worker as tasks, and the responses go to the requests'
// responders.
//
// When created with `DatabaseFileSource::with_offline`, the worker also owns
// the offline regions' `Downloads` beside the database, which posts its own
// work directly to the worker's queue.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use parking_lot::Mutex;

use crate::exec::queue::Queue;
use crate::offline::offline_download::Downloads;
use crate::resources::CacheDatabaseOperation;
use crate::storage::cache_policy;
use crate::storage::file_source::{Cache, FileSource};
use crate::storage::offline::{
    OfflineRegion, OfflineRegionDefinition, OfflineRegionDownloadState, OfflineRegionExpiry, OfflineRegionMetadata,
    OfflineRegionObserver, OfflineRegionStatus, OfflineRegions,
};
use crate::storage::offline_database::{DatabaseError, OfflineDatabase};
use crate::storage::request::Responder;
use crate::storage::resource::{Resource, StoragePolicy};
use crate::storage::response::{Reason, ResourceError, Response};

/// How long cache hits' `accessed` timestamps wait, so that the reads of a
/// map load share one write.
const ACCESSED_FLUSH_DELAY: Duration = Duration::from_millis(250);

/// The queue of a database's worker, whose tasks run on the database's
/// thread in the order they were posted. Once the database has dropped, the
/// worker has ended and the queue drops what is posted to it.
pub(crate) type DatabaseQueue = Queue<DatabaseWorker>;

/// What a database's worker owns, on the database's thread: the database,
/// and optionally the offline regions' downloads.
pub(crate) struct DatabaseWorker {
    pub(crate) db: OfflineDatabase,
    pub(crate) downloads: Option<Downloads>,
    #[cfg(test)]
    on_accessed_flush: Option<Box<dyn Fn() + Send>>,
}

/// Configuration enabling offline region downloads on a [`DatabaseWorker`].
pub(crate) struct OfflineWorkerConfig {
    pub(crate) network: Option<Arc<dyn FileSource>>,
    pub(crate) registry: Arc<crate::Registry>,
}

impl DatabaseWorker {
    /// The worker of a database at `cache_path`, optionally with offline
    /// downloads, whose tasks run from `queue`.
    pub(crate) fn new(
        queue: &DatabaseQueue,
        cache_path: &str,
        read_only: bool,
        offline: Option<OfflineWorkerConfig>,
    ) -> Self {
        let mut db = OfflineDatabase::open(cache_path, read_only);
        // A cache hit that leaves `accessed` timestamps to write, while no
        // write is due, makes one due. A failed write isn't retried until
        // the next cache hit, so an idle map stays idle.
        let due = Arc::new(AtomicBool::new(false));
        let flush = queue.clone();
        db.set_accessed_callback(Box::new(move || {
            if !due.swap(true, Ordering::Relaxed) {
                let due = Arc::clone(&due);
                flush.post_after(ACCESSED_FLUSH_DELAY, move |worker| {
                    due.store(false, Ordering::Relaxed);
                    worker.db.flush_accessed();
                    #[cfg(test)]
                    if let Some(hook) = &worker.on_accessed_flush {
                        hook();
                    }
                });
            }
        }));
        let downloads = offline.map(|config| Downloads::new(config.network, queue.clone(), config.registry));
        DatabaseWorker {
            db,
            downloads,
            #[cfg(test)]
            on_accessed_flush: None,
        }
    }

    /// Answers a request with the stored copy, whatever its freshness: its
    /// caching rules say how it may be used. Without a copy, the answer is a
    /// `NotFound` error.
    fn request(&mut self, resource: &Resource, responder: &Responder) {
        let offline_response =
            if resource.storage_policy == StoragePolicy::Volatile { None } else { self.db.get(resource) };
        let response = offline_response.unwrap_or_else(|| Response::not_found("Not found in offline database"));
        responder.send(response);
    }
}

/// The region `region_id`, or [`DatabaseError::RegionNotFound`] when the
/// database has none with that ID.
fn require_region(db: &mut OfflineDatabase, region_id: i64) -> Result<OfflineRegion, DatabaseError> {
    db.region(region_id)?.ok_or(DatabaseError::RegionNotFound(region_id))
}

fn require_downloads(downloads: &mut Option<Downloads>) -> Result<&mut Downloads, DatabaseError> {
    downloads.as_mut().ok_or_else(|| DatabaseError::Failed("Offline downloads unavailable.".to_owned()))
}

/// The `Database` file source: the ambient cache and the offline regions,
/// in an SQLite database that a worker thread owns. Its drop or
/// [`shut_down`](Self::shut_down) waits for the worker to end, unless it runs
/// on the worker's thread. When the worker's thread can't start, the source
/// logs why, fails each request, and drops the work sent to it.
pub struct DatabaseFileSource {
    queue: DatabaseQueue,
    /// The worker's thread, until the database shuts down.
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl DatabaseFileSource {
    /// A database at `cache_path`, created if needed; `":memory:"` keeps it
    /// in memory. For ambient caching only; use
    /// [`with_offline`](Self::with_offline) to also download offline regions.
    #[must_use]
    pub fn new(cache_path: &str) -> Self {
        Self::start(cache_path, false, None)
    }

    /// The database at `cache_path`, opened read-only: it answers requests
    /// but stores nothing.
    #[must_use]
    pub fn read_only(cache_path: &str) -> Self {
        Self::start(cache_path, true, None)
    }

    /// A database at `cache_path` whose offline regions download through
    /// `network` and read their styles against `registry`.
    #[must_use]
    pub fn with_offline(
        cache_path: &str,
        network: Option<Arc<dyn FileSource>>,
        registry: Arc<crate::Registry>,
    ) -> Self {
        Self::start(cache_path, false, Some(OfflineWorkerConfig { network, registry }))
    }

    /// [`with_offline`](Self::with_offline)'s worker at `cache_path`, and the
    /// queue that it and its downloads post to, with no thread: the caller
    /// runs the queue.
    #[cfg(feature = "bench")]
    pub(crate) fn region_worker(
        cache_path: &str,
        network: Arc<dyn FileSource>,
        registry: Arc<crate::Registry>,
    ) -> (DatabaseQueue, DatabaseWorker) {
        let queue = DatabaseQueue::new();
        let worker = DatabaseWorker::new(
            &queue,
            cache_path,
            false,
            Some(OfflineWorkerConfig { network: Some(network), registry }),
        );
        (queue, worker)
    }

    fn start(cache_path: &str, read_only: bool, offline: Option<OfflineWorkerConfig>) -> Self {
        let cache_path = cache_path.to_owned();
        let queue = DatabaseQueue::new();
        let own = queue.clone();
        let thread = crate::exec::thread::spawn("DatabaseFileSource", move || {
            own.run_until_closed(|| DatabaseWorker::new(&own, &cache_path, read_only, offline));
        })
        .ok();
        if thread.is_none() {
            queue.close();
        }
        DatabaseFileSource { queue, thread: Mutex::new(thread) }
    }

    /// Waits until every request and operation posted before this call has
    /// finished on the database thread.
    #[cfg(any(test, feature = "bench"))]
    pub fn flush(&self) {
        let (done, wait) = std::sync::mpsc::sync_channel(1);
        self.invoke(move |_| {
            let _ = done.send(());
        });
        let _ = wait.recv();
    }

    /// Holds the database thread until the guard drops (`crate::storage::tests::pause`).
    #[cfg(test)]
    pub(crate) fn pause(&self) -> crate::storage::tests::Paused {
        crate::storage::tests::pause(|hold| self.invoke(move |_| hold()))
    }

    /// Registers a test hook invoked after each timed `accessed` flush runs.
    #[cfg(test)]
    pub(crate) fn set_accessed_flush_hook(&self, hook: impl Fn() + Send + 'static) {
        self.invoke(move |worker| {
            worker.on_accessed_flush = Some(Box::new(hook));
        });
    }

    /// Whether a task waits on the database thread for its time to come,
    /// such as a write of cache hits' `accessed` timestamps.
    #[cfg(test)]
    pub(crate) fn has_timed_task(&self) -> bool {
        self.queue.next_deadline().is_some()
    }

    /// Runs cache maintenance on the database thread and reports its result there.
    pub fn maintain(
        &self,
        operation: CacheDatabaseOperation,
        callback: impl FnOnce(Result<(), DatabaseError>) + Send + 'static,
    ) {
        self.invoke(move |worker| {
            let result = match operation {
                CacheDatabaseOperation::Clear => worker.db.clear_ambient_cache(),
                CacheDatabaseOperation::Invalidate => worker.db.invalidate_ambient_cache(),
                CacheDatabaseOperation::Pack => worker.db.pack(),
                CacheDatabaseOperation::Reset => {
                    if let Some(downloads) = &mut worker.downloads {
                        downloads.clear();
                    }
                    worker.db.reset_database()
                }
            };
            callback(result);
        });
    }

    /// Limits the database to `size` bytes, evicting ambient resources to
    /// fit. Offline regions count towards the limit but are never evicted; 0
    /// disables the ambient cache. The callback runs on the database thread.
    pub fn set_maximum_ambient_cache_size(
        &self,
        size: u64,
        callback: impl FnOnce(Result<(), DatabaseError>) + Send + 'static,
    ) {
        self.invoke(move |worker| callback(worker.db.set_maximum_ambient_cache_size(size)));
    }

    /// Lists every region in the database. The callback runs on the database thread.
    pub fn list_offline_regions(&self, callback: impl FnOnce(Result<OfflineRegions, DatabaseError>) + Send + 'static) {
        self.invoke(move |t| callback(t.db.list_regions()));
    }

    /// Gets the region `region_id`, or `None` if the database has none with
    /// that id. The callback runs on the database thread.
    pub fn get_offline_region(
        &self,
        region_id: i64,
        callback: impl FnOnce(Result<Option<OfflineRegion>, DatabaseError>) + Send + 'static,
    ) {
        self.invoke(move |t| callback(t.db.region(region_id)));
    }

    /// Creates a region. The region starts inactive;
    /// [`set_offline_region_download_state`](Self::set_offline_region_download_state)
    /// starts its download. The callback runs on the database thread.
    pub fn create_offline_region(
        &self,
        definition: &OfflineRegionDefinition,
        metadata: &OfflineRegionMetadata,
        callback: impl FnOnce(Result<OfflineRegion, DatabaseError>) + Send + 'static,
    ) {
        let (definition, metadata) = (definition.clone(), metadata.clone());
        self.invoke(move |t| callback(t.db.create_region(&definition, &metadata)));
    }

    /// Replaces the region's metadata, and gives the updated region. Fails
    /// when the database has no region `region_id`. The callback runs on the
    /// database thread.
    pub fn update_offline_metadata(
        &self,
        region_id: i64,
        metadata: &OfflineRegionMetadata,
        callback: impl FnOnce(Result<OfflineRegion, DatabaseError>) + Send + 'static,
    ) {
        let metadata = metadata.clone();
        self.invoke(move |t| {
            let result = require_region(&mut t.db, region_id)
                .and_then(|_| t.db.update_metadata(region_id, &metadata))
                .and_then(|_| require_region(&mut t.db, region_id));
            callback(result);
        });
    }

    /// Sets the region's only observer, replacing the previous one; `None`
    /// removes it. Its methods run on the database thread. Fails when the
    /// database has no region `region_id`.
    pub fn set_offline_region_observer(
        &self,
        region_id: i64,
        observer: Option<Box<dyn OfflineRegionObserver + Send>>,
        callback: impl FnOnce(Result<(), DatabaseError>) + Send + 'static,
    ) {
        self.invoke(move |t| {
            let result = require_downloads(&mut t.downloads)
                .and_then(|downloads| downloads.download(&mut t.db, region_id))
                .map(|download| {
                    download.set_observer(observer.map(|observer| -> Box<dyn OfflineRegionObserver> { observer }));
                });
            callback(result);
        });
    }

    /// Starts or stops the region's download. Fails when the database has no
    /// region `region_id`. The callback runs on the database thread.
    pub fn set_offline_region_download_state(
        &self,
        region_id: i64,
        download_state: OfflineRegionDownloadState,
        callback: impl FnOnce(Result<(), DatabaseError>) + Send + 'static,
    ) {
        self.invoke(move |t| {
            let result = require_downloads(&mut t.downloads)
                .and_then(|downloads| downloads.download(&mut t.db, region_id))
                .map(|download| download.set_state(download_state));
            callback(result);
        });
    }

    /// Makes the changes that each `Some` holds, as
    /// [`update_offline_metadata`](Self::update_offline_metadata),
    /// [`set_offline_region_observer`](Self::set_offline_region_observer) and
    /// [`set_offline_region_download_state`](Self::set_offline_region_download_state)
    /// would, in one task, and gives the updated region. `observer` replaces
    /// the region's observer. A failure changes nothing: the metadata is
    /// saved before the observer and the download state, which can't fail,
    /// change. Fails when the database has no region `region_id`.
    pub fn update_offline_region(
        &self,
        region_id: i64,
        metadata: Option<OfflineRegionMetadata>,
        observer: Option<Box<dyn OfflineRegionObserver + Send>>,
        download_state: Option<OfflineRegionDownloadState>,
        callback: impl FnOnce(Result<OfflineRegion, DatabaseError>) + Send + 'static,
    ) {
        self.invoke(move |t| {
            let result = (|| {
                let mut region = require_region(&mut t.db, region_id)?;
                let download = if observer.is_some() || download_state.is_some() {
                    let downloads = require_downloads(&mut t.downloads)?;
                    Some(downloads.download(&mut t.db, region_id)?)
                } else {
                    None
                };
                if let Some(metadata) = metadata {
                    region.metadata = t.db.update_metadata(region_id, &metadata)?;
                }
                if let Some(download) = download {
                    if let Some(observer) = observer {
                        download.set_observer(Some(observer));
                    }
                    if let Some(download_state) = download_state {
                        download.set_state(download_state);
                    }
                }
                Ok(region)
            })();
            callback(result);
        });
    }

    /// Gives the region's download progress. Fails when the database has no
    /// region `region_id`. The callback runs on the database thread.
    pub fn get_offline_region_status(
        &self,
        region_id: i64,
        callback: impl FnOnce(Result<OfflineRegionStatus, DatabaseError>) + Send + 'static,
    ) {
        self.invoke(move |t| {
            let result = require_downloads(&mut t.downloads)
                .and_then(|downloads| downloads.download(&mut t.db, region_id))
                .map(|download| download.status(&mut t.db));
            callback(result);
        });
    }

    /// Gives how long the region's stored resources stay usable. Fails when
    /// the database has no region `region_id`. The callback runs on the
    /// database thread.
    pub fn get_offline_region_expiry(
        &self,
        region_id: i64,
        callback: impl FnOnce(Result<OfflineRegionExpiry, DatabaseError>) + Send + 'static,
    ) {
        self.invoke(move |t| {
            callback(require_region(&mut t.db, region_id).and_then(|_| t.db.region_expiry(region_id)));
        });
    }

    /// Copies the regions of another database, and the resources and tiles
    /// they use, into this one. Identical regions become one. The side
    /// database is only read and must already use the current schema. The
    /// callback runs on the database thread.
    pub fn merge_offline_regions(
        &self,
        side_database_path: &str,
        callback: impl FnOnce(Result<OfflineRegions, DatabaseError>) + Send + 'static,
    ) {
        let side_database_path = side_database_path.to_owned();
        self.invoke(move |t| callback(t.db.merge_database(&side_database_path)));
    }

    /// Stops the region's download and deletes the region, evicting the
    /// resources no other region uses. Fails when the database has no region
    /// `region_id`. The callback runs on the database thread.
    pub fn delete_offline_region(
        &self,
        region_id: i64,
        callback: impl FnOnce(Result<(), DatabaseError>) + Send + 'static,
    ) {
        self.invoke(move |t| {
            let result = require_region(&mut t.db, region_id).and_then(|region| {
                if let Some(downloads) = &mut t.downloads {
                    drop(downloads.remove(region_id));
                }
                t.db.delete_region(&region)
            });
            callback(result);
        });
    }

    /// Makes the region's resources stale, so maps revalidate them with
    /// their server when they next use them, and its next download refreshes
    /// them, which transfers nothing for resources that haven't changed.
    /// Resources that must revalidate can't be used until they have. The
    /// callback runs on the database thread.
    pub fn invalidate_offline_region(
        &self,
        region_id: i64,
        callback: impl FnOnce(Result<(), DatabaseError>) + Send + 'static,
    ) {
        self.invoke(move |t| {
            let result = require_region(&mut t.db, region_id).and_then(|_| t.db.invalidate_region(region_id));
            callback(result);
        });
    }

    /// Whether the current thread is this database's worker thread.
    #[must_use]
    pub fn is_on_database_thread(&self) -> bool {
        self.thread.lock().as_ref().is_some_and(|thread| thread.thread().id() == std::thread::current().id())
    }

    /// Runs `f` on the database thread, after the requests and operations
    /// sent before it.
    pub(crate) fn invoke(&self, f: impl FnOnce(&mut DatabaseWorker) + Send + 'static) {
        self.queue.post(f);
    }

    /// Stops the database, as its drop does, for an owner that must know
    /// its worker has ended although the database may be held elsewhere.
    /// The first call waits for the worker, unless it runs on the worker's
    /// thread; a later call returns at once, so one owner shuts it down.
    /// The work sent after drops, and requests fail as when the thread
    /// didn't start.
    pub fn shut_down(&self) {
        self.queue.stop();
        // Released before the join, as the thread may load from this source
        // meanwhile.
        let thread = self.thread.lock().take();
        if let Some(thread) = thread
            && thread.thread().id() != std::thread::current().id()
        {
            let _ = thread.join();
        }
    }
}

impl Drop for DatabaseFileSource {
    fn drop(&mut self) {
        self.shut_down();
    }
}

impl Cache for DatabaseFileSource {
    fn put(&self, resource: &Resource, response: &Response) {
        if !cache_policy::is_storable(resource, response) {
            return;
        }
        let resource = resource.clone();
        let response = response.clone();
        self.invoke(move |t| {
            t.db.put(&resource, &response);
        });
    }
}

impl FileSource for DatabaseFileSource {
    fn load(&self, resource: &Resource, responder: Responder) {
        if self.thread.lock().is_none() || self.queue.is_closed() {
            responder.send(Response::error(ResourceError::new(Reason::Other, "The database's thread isn't running.")));
            return;
        }
        let resource = resource.clone();
        self.invoke(move |worker| {
            if !responder.is_cancelled() {
                worker.request(&resource, &responder);
            }
        });
    }

    fn can_request(&self, resource: &Resource) -> bool {
        cache_policy::can_cache(resource)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;

    use super::*;
    use crate::storage::FileSourceExt;

    #[test]
    fn loads_fail_immediately_after_the_worker_panics() {
        let database = DatabaseFileSource::new(":memory:");
        database.invoke(|_| panic!("database task failed"));
        let (pending, closed) = mpsc::channel::<()>();
        database.invoke(move |_| drop(pending));
        assert!(closed.recv().is_err());

        let (tx, rx) = mpsc::channel();
        let _request = database.request(&Resource::style("https://example.com/style.json"), move |response| {
            tx.send(response.error_ref().cloned()).unwrap();
        });
        assert_eq!(rx.try_recv().unwrap().unwrap().reason, Reason::Other);
        drop(database);
    }

    #[test]
    fn a_drop_waits_for_the_work_sent_before() {
        let database = DatabaseFileSource::new(":memory:");
        let ran = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&ran);
        database.invoke(move |_| flag.store(true, Ordering::SeqCst));
        drop(database);
        assert!(ran.load(Ordering::SeqCst));
    }

    /// The last owner of a database may drop it on the database's thread.
    #[test]
    fn a_database_dropped_on_its_own_thread_ends() {
        let database = DatabaseFileSource::new(":memory:");
        let queue = database.queue.clone();
        let (dropped, done) = mpsc::channel();
        queue.post(move |_| {
            drop(database);
            dropped.send(()).unwrap();
        });
        done.recv().expect("the drop returns");
    }
}
