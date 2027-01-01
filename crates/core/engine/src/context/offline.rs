//! Direct synchronous access to the offline regions in a [`Context`]'s cache
//! database.

#[cfg(not(has_cache_database))]
use std::marker::PhantomData;
#[cfg(has_cache_database)]
use std::path::Path;

use mln_style::error::Error;

#[cfg(has_cache_database)]
use crate::storage::DatabaseFileSource;
use crate::storage::offline::{
    OfflineRegion, OfflineRegionDefinition, OfflineRegionDownloadState, OfflineRegionExpiry, OfflineRegionMetadata,
    OfflineRegionObserver, OfflineRegionStatus,
};
#[cfg(has_cache_database)]
use crate::storage::offline_database::DatabaseError;

/// The offline regions in a [`Context`](super::Context)'s cache database, from
/// [`Context::offline`](super::Context::offline).
///
/// Operations run on the cache database's worker thread and wait for the
/// result. On builds without a cache database (`sqlite-cache` disabled or
/// `wasm32`), [`Context::offline`](super::Context::offline) fails with
/// [`ErrorKind::Unsupported`](mln_style::error::ErrorKind).
pub struct Offline<'a> {
    #[cfg(has_cache_database)]
    database: &'a DatabaseFileSource,
    #[cfg(not(has_cache_database))]
    _marker: PhantomData<&'a super::Context>,
}

#[cfg(has_cache_database)]
pub(super) fn await_db<T: Send + 'static>(
    database: &DatabaseFileSource,
    call: impl FnOnce(Box<dyn FnOnce(Result<T, DatabaseError>) + Send>),
) -> Result<T, Error> {
    if database.is_on_database_thread() {
        return Err(Error::invalid_state("cannot wait on the cache database from its own callback thread"));
    }
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    call(Box::new(move |result| {
        let _ = tx.send(result);
    }));
    match rx.recv() {
        Ok(result) => result.map_err(Into::into),
        Err(_) => Err(Error::cancelled("the cache database shut down before completing the operation")),
    }
}

#[cfg(has_cache_database)]
impl<'a> Offline<'a> {
    pub(super) fn new(database: &'a DatabaseFileSource) -> Self {
        Offline { database }
    }

    /// Creates a region. It does not start downloading until
    /// [`set_region_download_state`](Self::set_region_download_state) activates
    /// it.
    pub fn create_region(
        &self,
        definition: &OfflineRegionDefinition,
        metadata: &OfflineRegionMetadata,
    ) -> Result<OfflineRegion, Error> {
        await_db(self.database, |reply| self.database.create_offline_region(definition, metadata, reply))
    }

    /// The region `region_id`, or `None` when the database has none.
    pub fn region(&self, region_id: i64) -> Result<Option<OfflineRegion>, Error> {
        await_db(self.database, |reply| self.database.get_offline_region(region_id, reply))
    }

    /// Every region in the database.
    pub fn regions(&self) -> Result<Vec<OfflineRegion>, Error> {
        await_db(self.database, |reply| self.database.list_offline_regions(reply))
    }

    /// Copies the regions of another cache database into this one, and returns
    /// this database's copy of each. A region already present isn't copied
    /// again.
    ///
    /// Fails with [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind)
    /// when `side_database_path` names no existing readable database file.
    pub fn merge_regions(&self, side_database_path: &str) -> Result<Vec<OfflineRegion>, Error> {
        Self::check_side_database(side_database_path)?;
        await_db(self.database, |reply| self.database.merge_offline_regions(side_database_path, reply))
    }

    /// Checks that `path` names an existing file that opens for reading. SQLite
    /// would otherwise take an empty path, `:memory:` or a `file:` URI for an
    /// in-memory database, and create a missing file.
    pub fn check_side_database(path: &str) -> Result<(), Error> {
        let unreadable = || Error::invalid_argument("side database path must name an existing readable database file");
        if path.is_empty() || path.starts_with(':') || path.starts_with("file:") || !Path::new(path).is_file() {
            return Err(unreadable());
        }
        std::fs::File::open(path).map(drop).map_err(|_| unreadable())
    }

    /// Applies the supplied changes in one database task and returns the
    /// updated region. Each `None` leaves that setting unchanged. A new
    /// observer sees the download state change in the same update. It runs
    /// on the database thread, with the same restrictions as
    /// [`set_region_observer`](Self::set_region_observer). Use that method to
    /// remove an observer.
    ///
    /// A failure leaves the region unchanged. A missing region returns
    /// [`ErrorKind::NotFound`](mln_style::error::ErrorKind).
    pub fn update_region(
        &self,
        region_id: i64,
        metadata: Option<OfflineRegionMetadata>,
        observer: Option<Box<dyn OfflineRegionObserver + Send>>,
        download_state: Option<OfflineRegionDownloadState>,
    ) -> Result<OfflineRegion, Error> {
        await_db(self.database, |reply| {
            self.database.update_offline_region(region_id, metadata, observer, download_state, reply);
        })
    }

    /// Replaces a region's metadata and returns the updated region.
    pub fn update_region_metadata(
        &self,
        region_id: i64,
        metadata: &OfflineRegionMetadata,
    ) -> Result<OfflineRegion, Error> {
        await_db(self.database, |reply| self.database.update_offline_metadata(region_id, metadata, reply))
    }

    /// A region's download progress.
    pub fn region_status(&self, region_id: i64) -> Result<OfflineRegionStatus, Error> {
        await_db(self.database, |reply| self.database.get_offline_region_status(region_id, reply))
    }

    /// How long a region's stored resources stay usable.
    pub fn region_expiry(&self, region_id: i64) -> Result<OfflineRegionExpiry, Error> {
        await_db(self.database, |reply| self.database.get_offline_region_expiry(region_id, reply))
    }

    /// Replaces the observer for a region's download, or removes it with
    /// `None`. Observer callbacks run on the database thread and must not call
    /// synchronous [`Offline`] or cache maintenance methods on the same
    /// [`Context`](super::Context).
    pub fn set_region_observer(
        &self,
        region_id: i64,
        observer: Option<Box<dyn OfflineRegionObserver + Send>>,
    ) -> Result<(), Error> {
        await_db(self.database, |reply| self.database.set_offline_region_observer(region_id, observer, reply))
    }

    /// Starts or pauses a region's download.
    pub fn set_region_download_state(&self, region_id: i64, state: OfflineRegionDownloadState) -> Result<(), Error> {
        await_db(self.database, |reply| self.database.set_offline_region_download_state(region_id, state, reply))
    }

    /// Makes each resource of a region stale so maps revalidate it with its
    /// server when next used, and the next download refreshes it.
    pub fn invalidate_region(&self, region_id: i64) -> Result<(), Error> {
        await_db(self.database, |reply| self.database.invalidate_offline_region(region_id, reply))
    }

    /// Deletes a region together with the resources no other region uses.
    pub fn delete_region(&self, region_id: i64) -> Result<(), Error> {
        await_db(self.database, |reply| self.database.delete_offline_region(region_id, reply))
    }
}

#[cfg(not(has_cache_database))]
impl Offline<'_> {
    pub fn create_region(
        &self,
        definition: &OfflineRegionDefinition,
        metadata: &OfflineRegionMetadata,
    ) -> Result<OfflineRegion, Error> {
        let _ = (definition, metadata, self._marker);
        Err(super::no_database())
    }

    pub fn region(&self, region_id: i64) -> Result<Option<OfflineRegion>, Error> {
        let _ = (region_id, self._marker);
        Err(super::no_database())
    }

    pub fn regions(&self) -> Result<Vec<OfflineRegion>, Error> {
        let _ = self._marker;
        Err(super::no_database())
    }

    pub fn merge_regions(&self, side_database_path: &str) -> Result<Vec<OfflineRegion>, Error> {
        let _ = (side_database_path, self._marker);
        Err(super::no_database())
    }

    pub fn update_region(
        &self,
        region_id: i64,
        metadata: Option<OfflineRegionMetadata>,
        observer: Option<Box<dyn OfflineRegionObserver + Send>>,
        download_state: Option<OfflineRegionDownloadState>,
    ) -> Result<OfflineRegion, Error> {
        let _ = (region_id, metadata, observer, download_state, self._marker);
        Err(super::no_database())
    }

    pub fn update_region_metadata(
        &self,
        region_id: i64,
        metadata: &OfflineRegionMetadata,
    ) -> Result<OfflineRegion, Error> {
        let _ = (region_id, metadata, self._marker);
        Err(super::no_database())
    }

    pub fn region_status(&self, region_id: i64) -> Result<OfflineRegionStatus, Error> {
        let _ = (region_id, self._marker);
        Err(super::no_database())
    }

    pub fn region_expiry(&self, region_id: i64) -> Result<OfflineRegionExpiry, Error> {
        let _ = (region_id, self._marker);
        Err(super::no_database())
    }

    pub fn set_region_observer(
        &self,
        region_id: i64,
        observer: Option<Box<dyn OfflineRegionObserver + Send>>,
    ) -> Result<(), Error> {
        let _ = (region_id, observer, self._marker);
        Err(super::no_database())
    }

    pub fn set_region_download_state(&self, region_id: i64, state: OfflineRegionDownloadState) -> Result<(), Error> {
        let _ = (region_id, state, self._marker);
        Err(super::no_database())
    }

    pub fn invalidate_region(&self, region_id: i64) -> Result<(), Error> {
        let _ = (region_id, self._marker);
        Err(super::no_database())
    }

    pub fn delete_region(&self, region_id: i64) -> Result<(), Error> {
        let _ = (region_id, self._marker);
        Err(super::no_database())
    }

    /// Checks that `path` names an existing file that opens for reading.
    pub fn check_side_database(_path: &str) -> Result<(), Error> {
        Err(super::no_database())
    }
}

#[cfg(all(test, has_cache_database))]
mod tests {
    use std::sync::Arc;
    use std::sync::mpsc::{Sender, channel};

    use mln_style::error::ErrorKind;
    use mln_style::geo::LatLngBounds;

    use super::*;
    use crate::storage::offline::OfflineRegionDownloadState::Active;
    use crate::storage::offline::OfflineTilePyramidRegionDefinition;
    use crate::storage::stub_file_source::{ResponseType, StubFileSource};

    struct Observer(Sender<OfflineRegionDownloadState>);

    impl OfflineRegionObserver for Observer {
        fn status_changed(&self, status: OfflineRegionStatus) {
            let _ = self.0.send(status.download_state);
        }
    }

    fn create_region(offline: &Offline<'_>) -> Result<OfflineRegion, Error> {
        let definition = OfflineTilePyramidRegionDefinition::new(
            "https://example.com/style.json",
            LatLngBounds::world(),
            0.0,
            0.0,
            1.0,
            false,
        )?;
        offline.create_region(&definition.into(), &Vec::new())
    }

    #[test]
    fn a_database_worker_panic_cancels_waiting_and_later_region_queries() {
        let database = DatabaseFileSource::with_offline(":memory:", None, crate::tests::registry());
        let paused = database.pause();
        database.invoke(|_| panic!("database task failed"));
        let waiting = await_db(&database, |reply| {
            database.list_offline_regions(reply);
            drop(paused);
        });
        assert_eq!(waiting.unwrap_err().kind(), ErrorKind::Cancelled);
        assert_eq!(Offline::new(&database).regions().unwrap_err().kind(), ErrorKind::Cancelled);
    }

    #[test]
    fn updating_a_region_installs_the_observer_before_starting_the_download() {
        let network = Arc::new(StubFileSource::new(ResponseType::Manual));
        let database = DatabaseFileSource::with_offline(":memory:", Some(network), crate::tests::registry());
        let offline = Offline::new(&database);
        let region = create_region(&offline).unwrap();
        let (tx, rx) = channel();
        let updated = offline
            .update_region(region.id, Some(b"new".to_vec()), Some(Box::new(Observer(tx))), Some(Active))
            .unwrap();
        assert_eq!(updated.metadata, b"new");
        assert_eq!(rx.try_recv().unwrap(), Active);

        assert_eq!(offline.regions().unwrap(), [updated]);
        assert_eq!(offline.region_status(region.id).unwrap().download_state, Active);
    }

    #[test]
    fn a_failed_download_update_leaves_region_metadata_unchanged() {
        // With no network source the database can save metadata but can't start a download.
        let database = DatabaseFileSource::with_offline(":memory:", None, crate::tests::registry());
        let offline = Offline::new(&database);
        let region = create_region(&offline).unwrap();
        let update = |id| offline.update_region(id, Some(b"new".to_vec()), None, Some(Active));
        assert_eq!(update(region.id).unwrap_err().kind(), ErrorKind::Failed);
        assert_eq!(update(region.id + 1).unwrap_err().kind(), ErrorKind::NotFound);
        assert_eq!(offline.regions().unwrap(), [region]);
    }
}
