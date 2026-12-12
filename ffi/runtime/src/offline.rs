//! The offline regions in a runtime's cache database, delegated to
//! [`mln_engine::Context::offline`].

use mln_engine::Offline as EngineOffline;
use mln_engine::offline::{DatabaseFileSourceExt, RegionDatabase};
use mln_engine::storage::ResourceError;
use mln_engine::storage::offline::{
    OfflineRegion, OfflineRegionDefinition, OfflineRegionExpiry, OfflineRegionMetadata, OfflineRegionObserver,
    OfflineRegionStatus,
};
use mln_style::error::Error;

use crate::completion::{Reply, Resolver};
use crate::event::{EventMask, EventSource, RuntimeEvent, RuntimeEventKind};
use crate::offline_update::OfflineRegionUpdate;
use crate::runtime::{CoreQueue, Runtime, RuntimeCore, post, reply_on};

/// The offline regions in a runtime's cache database, from
/// [`Runtime::offline`]. Each call is a command of the runtime, and the
/// regions download on the database's thread.
pub struct Offline<'a> {
    runtime: &'a Runtime,
}

impl<'a> Offline<'a> {
    pub(crate) fn new(runtime: &'a Runtime) -> Self {
        Offline { runtime }
    }

    /// Creates a region. It doesn't download until
    /// [`update_region`](Self::update_region) starts it.
    pub fn create_region(
        &self,
        definition: OfflineRegionDefinition,
        metadata: OfflineRegionMetadata,
        reply: Reply<OfflineRegion>,
    ) -> Result<(), Error> {
        self.runtime.offline_command(reply, move |database, core, resolver| {
            database.create_offline_region(&definition, &metadata, reply_on(core.queue.clone(), resolver));
        })
    }

    /// The region `region_id`, or `None` when the database has none.
    pub fn region(&self, region_id: i64, reply: Reply<Option<OfflineRegion>>) -> Result<(), Error> {
        self.runtime.offline_command(reply, move |database, core, resolver| {
            database.get_offline_region(region_id, reply_on(core.queue.clone(), resolver));
        })
    }

    /// Every region in the database.
    pub fn regions(&self, reply: Reply<Vec<OfflineRegion>>) -> Result<(), Error> {
        self.runtime.offline_command(reply, move |database, core, resolver| {
            database.list_offline_regions(reply_on(core.queue.clone(), resolver));
        })
    }

    /// Copies the regions of another cache database into this one, and gives
    /// this database's copy of each. A region that this database has already
    /// isn't copied again. The other database only needs to be readable.
    ///
    /// Fails with [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind) when
    /// `side_database_path` names no database file that opens for reading.
    /// That check opens the file on the calling thread.
    pub fn merge_regions(
        &self,
        side_database_path: impl Into<String>,
        reply: Reply<Vec<OfflineRegion>>,
    ) -> Result<(), Error> {
        let side_database_path = side_database_path.into();
        EngineOffline::check_side_database(&side_database_path)?;
        self.runtime.offline_command(reply, move |database, core, resolver| {
            database.merge_offline_regions(&side_database_path, reply_on(core.queue.clone(), resolver));
        })
    }

    /// Changes the settings of a region that `update` sets, and gives the
    /// region. Fails with [`ErrorKind::NotFound`](mln_style::error::ErrorKind),
    /// changing nothing, when the database has no region `region_id`, and with
    /// `InvalidArgument` for observed events with map events.
    pub fn update_region(
        &self,
        region_id: i64,
        update: OfflineRegionUpdate,
        reply: Reply<OfflineRegion>,
    ) -> Result<(), Error> {
        if let Some(events) = update.observed_events
            && events.bits() & !EventMask::ALL_RUNTIME_EVENTS.bits() != 0
        {
            return Err(Error::invalid_argument("an offline region reports only runtime events"));
        }
        self.runtime.offline_command(reply, move |database, core, resolver| {
            update_region(database, core, region_id, update, resolver);
        })
    }

    /// A region's download progress.
    pub fn region_status(&self, region_id: i64, reply: Reply<OfflineRegionStatus>) -> Result<(), Error> {
        self.runtime.offline_command(reply, move |database, core, resolver| {
            database.get_offline_region_status(region_id, reply_on(core.queue.clone(), resolver));
        })
    }

    /// How long a region's stored resources stay usable. Before
    /// [`usable_offline_until`](OfflineRegionExpiry::usable_offline_until), a
    /// download refreshes them.
    pub fn region_expiry(&self, region_id: i64, reply: Reply<OfflineRegionExpiry>) -> Result<(), Error> {
        self.runtime.offline_command(reply, move |database, core, resolver| {
            database.get_offline_region_expiry(region_id, reply_on(core.queue.clone(), resolver));
        })
    }

    /// Makes each resource of a region stale, so maps check it with its
    /// server when they next use it, and the region's next download
    /// refreshes them all. The region keeps its resources, which stay usable
    /// unless their server requires checking them first.
    pub fn invalidate_region(&self, region_id: i64, reply: Reply<()>) -> Result<(), Error> {
        self.runtime.offline_command(reply, move |database, core, resolver| {
            database.invalidate_offline_region(region_id, reply_on(core.queue.clone(), resolver));
        })
    }

    /// Deletes a region, with the resources that no other region uses.
    pub fn delete_region(&self, region_id: i64, reply: Reply<()>) -> Result<(), Error> {
        self.runtime.offline_command(reply, move |database, core, resolver| {
            database.delete_offline_region(region_id, reply_on(core.queue.clone(), resolver));
        })
    }
}

/// Makes the changes that `update` holds in one database task, and resolves
/// with the region. A failure, such as a missing region, changes nothing, and
/// updates apply in the order they were sent.
fn update_region(
    database: &RegionDatabase,
    core: &RuntimeCore,
    region_id: i64,
    update: OfflineRegionUpdate,
    resolver: Resolver<OfflineRegion>,
) {
    let queue = core.queue.clone();
    // An observer of no events reports nothing, as no observer would.
    let observer = update.observed_events.map(|events| -> Box<dyn OfflineRegionObserver + Send> {
        Box::new(RegionObserver { region_id, events, queue: queue.clone() })
    });
    database.update_offline_region(
        region_id,
        update.metadata,
        observer,
        update.download_state,
        reply_on(queue, resolver),
    );
}

/// Sends an observed region's download events to the runtime's handler, on
/// the runtime's thread.
struct RegionObserver {
    region_id: i64,
    events: EventMask,
    queue: CoreQueue,
}

impl RegionObserver {
    fn send(&self, kind: RuntimeEventKind) {
        if !self.events.contains(kind.event_type()) {
            return;
        }
        let event = RuntimeEvent { source: EventSource::Runtime, kind };
        post(&self.queue, move |core, outbox| core.send_events(vec![event], outbox));
    }
}

impl OfflineRegionObserver for RegionObserver {
    fn status_changed(&self, status: OfflineRegionStatus) {
        self.send(RuntimeEventKind::OfflineRegionStatusChanged { region_id: self.region_id, status });
    }

    fn response_error(&self, error: ResourceError) {
        self.send(RuntimeEventKind::OfflineRegionResponseError { region_id: self.region_id, error });
    }
}
