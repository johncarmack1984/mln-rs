//! Resource loading: `Resource`, `Response`, the `FileSource` trait, the
//! [`Loader`] over the built-in file sources (assets, local files, MBTiles,
//! PMTiles, the cache database and the network), `OfflineDatabase` and the
//! offline region definitions. `OfflineDownload` is in `offline`.
//!
//! `sqlite-cache` (on by default) holds everything that needs SQLite:
//! `OfflineDatabase`, the database file source and the MBTiles file source.
//! Without it, a `Loader` caches only with `memory-cache`, natively (the web
//! build relies on the browser's HTTP cache).

#[cfg(target_os = "android")]
pub mod android;
#[cfg(any(has_cache_database, feature = "pmtiles", test))]
mod archive_tilejson;
#[cfg(not(target_family = "wasm"))]
mod asset_file_source;
pub mod cache_policy;
pub mod chrono;
pub mod compression;
pub mod constants;
#[cfg(has_cache_database)]
pub(crate) mod database_file_source;
#[cfg(target_family = "wasm")]
mod fetch_transport;
pub(crate) mod file_source;
#[cfg(target_os = "android")]
mod http_engine_transport;
pub(crate) mod http_header;
mod http_timeout;
pub(crate) mod http_transport;
#[cfg(target_os = "android")]
mod http_url_connection_transport;
mod loader;
#[cfg(not(target_family = "wasm"))]
mod local_file_request;
#[cfg(not(target_family = "wasm"))]
mod local_file_source;
#[cfg(has_cache_database)]
mod mbtiles_file_source;
#[cfg(all(feature = "memory-cache", not(target_family = "wasm")))]
mod memory_cache;
#[cfg(has_cache_database)]
mod merge_sideloaded;
mod network_monitor;
pub mod network_status;
#[cfg(target_vendor = "apple")]
mod nsurlsession_transport;
pub mod offline;
#[cfg(has_cache_database)]
pub(crate) mod offline_database;
#[cfg(has_cache_database)]
mod offline_schema;
pub(crate) mod online_file_source;
#[cfg(feature = "pmtiles")]
mod pmtiles_file_source;
#[cfg(not(any(target_family = "wasm", target_vendor = "apple")))]
mod redirect;
pub(crate) mod request;
pub mod resource;
mod resource_options;
pub mod resource_transform;
pub mod response;
#[cfg(all(any(test, feature = "bench"), not(target_family = "wasm")))]
#[doc(hidden)]
pub mod simulated_network;
#[cfg(any(test, feature = "stub-file-source"))]
pub mod stub_file_source;
pub(crate) mod token;
#[cfg(not(any(target_family = "wasm", target_vendor = "apple", target_os = "android")))]
mod ureq_transport;

#[cfg(has_cache_database)]
pub use database_file_source::DatabaseFileSource;
#[cfg(has_ambient_cache)]
pub use file_source::Cache;
pub use file_source::{FileSource, FileSourceExt};
pub use loader::{Loader, LoaderBuilder};
#[cfg(all(feature = "memory-cache", not(target_family = "wasm")))]
pub use memory_cache::MemoryCache;
pub use online_file_source::OnlineFileSource;
pub use request::{Callback, Request, Responder};
pub use resource::{Kind, LoadingMethod, Prior, RequestOrder, Resource, StoragePolicy, TileAddressing, TileFormat};
pub use resource_options::ResourceOptions;
pub use response::{Data, ResourceError, Response, ResponseBody};

#[cfg(test)]
pub(crate) mod tests;
