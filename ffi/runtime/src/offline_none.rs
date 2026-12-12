//! The offline regions of a runtime without a cache database, which has none:
//! the browser build, where the browser caches the runtime's requests, and a
//! build without the `sqlite-cache` feature. Each call fails with
//! [`ErrorKind::Unsupported`](mln_style::error::ErrorKind).

use mln_engine::storage::offline::{
    OfflineRegion, OfflineRegionDefinition, OfflineRegionExpiry, OfflineRegionMetadata, OfflineRegionStatus,
};
use mln_style::error::Error;

use crate::completion::Reply;
use crate::offline_update::OfflineRegionUpdate;
use crate::runtime::Runtime;

/// The offline regions in a runtime's cache database, from
/// [`Runtime::offline`]: none without a cache database.
pub struct Offline<'a> {
    runtime: &'a Runtime,
}

fn no_database(runtime: &Runtime) -> Result<(), Error> {
    let _ = runtime;
    Err(crate::runtime::no_database())
}

#[expect(clippy::needless_pass_by_value, reason = "stub signatures match offline.rs")]
impl<'a> Offline<'a> {
    pub(crate) fn new(runtime: &'a Runtime) -> Self {
        Offline { runtime }
    }

    pub fn create_region(
        &self,
        definition: OfflineRegionDefinition,
        metadata: OfflineRegionMetadata,
        reply: Reply<OfflineRegion>,
    ) -> Result<(), Error> {
        let _ = (definition, metadata, reply);
        no_database(self.runtime)
    }

    pub fn region(&self, region_id: i64, reply: Reply<Option<OfflineRegion>>) -> Result<(), Error> {
        let _ = (region_id, reply);
        no_database(self.runtime)
    }

    pub fn regions(&self, reply: Reply<Vec<OfflineRegion>>) -> Result<(), Error> {
        let _ = reply;
        no_database(self.runtime)
    }

    pub fn merge_regions(
        &self,
        side_database_path: impl Into<String>,
        reply: Reply<Vec<OfflineRegion>>,
    ) -> Result<(), Error> {
        let _ = (side_database_path.into(), reply);
        no_database(self.runtime)
    }

    pub fn update_region(
        &self,
        region_id: i64,
        update: OfflineRegionUpdate,
        reply: Reply<OfflineRegion>,
    ) -> Result<(), Error> {
        let _ = (region_id, update, reply);
        no_database(self.runtime)
    }

    pub fn region_status(&self, region_id: i64, reply: Reply<OfflineRegionStatus>) -> Result<(), Error> {
        let _ = (region_id, reply);
        no_database(self.runtime)
    }

    pub fn region_expiry(&self, region_id: i64, reply: Reply<OfflineRegionExpiry>) -> Result<(), Error> {
        let _ = (region_id, reply);
        no_database(self.runtime)
    }

    pub fn invalidate_region(&self, region_id: i64, reply: Reply<()>) -> Result<(), Error> {
        let _ = (region_id, reply);
        no_database(self.runtime)
    }

    pub fn delete_region(&self, region_id: i64, reply: Reply<()>) -> Result<(), Error> {
        let _ = (region_id, reply);
        no_database(self.runtime)
    }
}
