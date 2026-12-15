use crate::exec::pool::Pool;
use crate::storage::constants::FILE_PROTOCOL;
use crate::storage::file_source::FileSource;
use crate::storage::local_file_request::{decode_url_path, local_file_response};
use crate::storage::request::Responder;
use crate::storage::resource::Resource;
use crate::storage::response::{Reason, ResourceError, Response};

fn accepts_url(url: &str) -> bool {
    url.starts_with(FILE_PROTOCOL)
}

/// The percent-decoded path after `file://`. On Android, a query or fragment
/// ends it.
fn path_from_file_url(url: &str) -> Vec<u8> {
    let url = url.strip_prefix(FILE_PROTOCOL).unwrap_or(url);
    #[cfg(target_os = "android")]
    let url = crate::storage::android::url_path(url);
    decode_url_path(url)
}

/// The file at a `file://` URL, or its error.
fn file_response(resource: &Resource) -> Response {
    if !accepts_url(&resource.url) {
        return Response::error(ResourceError::new(Reason::Other, "Invalid file URL"));
    }
    let path = path_from_file_url(&resource.url);
    #[cfg(target_os = "android")]
    if let Some(name) = crate::storage::android::app_asset_name(&path) {
        return crate::storage::android::asset_response(name, resource.data_range);
    }
    local_file_response(&path, resource.data_range)
}

/// The `FileSystem` file source: `file://` URLs, read on a thread pool. On
/// Android, the files under `crate::storage::android::APP_ASSETS` are the app's
/// assets.
pub(crate) struct LocalFileSource {
    pool: Pool,
}

impl LocalFileSource {
    /// Reads files on `pool`.
    #[must_use]
    pub(crate) fn new(pool: Pool) -> Self {
        LocalFileSource { pool }
    }
}

impl FileSource for LocalFileSource {
    fn load(&self, resource: &Resource, responder: Responder) {
        let resource = resource.clone();
        self.pool.spawn(move || {
            if !responder.is_cancelled() {
                responder.send(file_response(&resource));
            }
        });
    }

    fn can_request(&self, resource: &Resource) -> bool {
        accepts_url(&resource.url)
    }
}
