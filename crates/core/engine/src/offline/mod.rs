//! Offline regions: `OfflineDownload`, which downloads an offline region's
//! resources into the `OfflineDatabase`, and `Downloads`, which keeps a
//! database's downloads beside it on the database's worker.

pub(crate) mod offline_download;
#[cfg(feature = "sqlite-cache")]
mod scan_cover;

#[cfg(test)]
mod tests;
