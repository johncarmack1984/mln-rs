//! Shared HTTP cache-lookup policy and 304 revalidation rules: freshness,
//! `must-revalidate` withholding, 304 validator merging, and storage
//! eligibility.

use crate::storage::chrono::Timestamp;
#[cfg(has_ambient_cache)]
use crate::storage::constants::{ASSET_PROTOCOL, FILE_PROTOCOL};
use crate::storage::resource::Prior;
#[cfg(has_ambient_cache)]
use crate::storage::resource::{Resource, StoragePolicy};
use crate::storage::response::{Response, ResponseBody};

/// URL key for non-tile resources, encoding `data_range` so PMTiles byte
/// ranges don't collide on the archive URL.
#[must_use]
#[cfg(has_ambient_cache)]
pub(crate) fn resource_url(resource: &Resource) -> String {
    match resource.data_range {
        None => resource.url.clone(),
        Some((first, last)) => {
            let sep = if resource.url.contains('?') { '&' } else { '?' };
            format!("{}{sep}_mlnRange={first}-{last}", resource.url)
        }
    }
}

/// Whether a cache file source (SQLite or memory) can answer `resource`.
#[must_use]
#[cfg(has_ambient_cache)]
pub(crate) fn can_cache(resource: &Resource) -> bool {
    resource.loading_method.allows_cache()
        && !resource.url.starts_with(ASSET_PROTOCOL)
        && !resource.url.starts_with(FILE_PROTOCOL)
}

/// Whether `response` for `resource` may be stored in an ambient cache.
#[must_use]
#[cfg(has_ambient_cache)]
pub(crate) fn is_storable(resource: &Resource, response: &Response) -> bool {
    resource.storage_policy != StoragePolicy::Volatile
        && !response.no_store
        && !matches!(response.body, ResponseBody::Error(_) | ResponseBody::AbsentTile)
}

/// What a caller should do with a response returned from a cache lookup.
#[derive(Debug)]
pub enum CacheDecision {
    /// Deliver `response` immediately and revalidate at low priority using
    /// `prior` once stale.
    UseAndRevalidate { response: Response, prior: Prior },
    /// Do not deliver yet (`must-revalidate` and stale): revalidate at regular
    /// priority carrying `prior` (including its withheld bytes).
    WithholdAndRevalidate { prior: Prior },
    /// No usable cached copy (cache miss, error, or un-revalidatable empty
    /// copy): fetch from the network normally.
    Miss,
}

/// Evaluates a cache lookup `response` at `now` under RFC 9111 caching rules.
#[must_use]
pub fn evaluate_cached(response: Response, now: Timestamp) -> CacheDecision {
    match response.body {
        ResponseBody::Data(_) | ResponseBody::NoContent | ResponseBody::AbsentTile => {
            if response.caching.is_usable(now) {
                let prior = Prior::from_response(&response);
                CacheDecision::UseAndRevalidate { response, prior }
            } else if response.data().is_some() {
                let prior = Prior::withholding(&response);
                CacheDecision::WithholdAndRevalidate { prior }
            } else {
                CacheDecision::Miss
            }
        }
        ResponseBody::NotModified | ResponseBody::Error(_) => CacheDecision::Miss,
    }
}

/// Merges a 304 Not Modified's missing validators (`modified`, `etag`) from
/// `prior` without replacing the `NotModified` body.
#[must_use]
pub fn merge_not_modified_validators(prior: Option<&Prior>, mut response: Response) -> Response {
    if !response.is_not_modified() {
        return response;
    }
    if let Some(prior) = prior {
        response.modified = response.modified.or(prior.modified);
        if response.etag.is_none() {
            response.etag.clone_from(&prior.etag);
        }
    }
    response
}

/// Restores any withheld `must-revalidate` body on 304 and advances `prior`
/// from a non-error, already-merged network `response`.
#[must_use]
pub fn resolve_network_response(prior: &mut Option<Prior>, mut response: Response) -> Response {
    response = merge_not_modified_validators(prior.as_ref(), response);
    if response.is_not_modified()
        && let Some(data) = prior.as_mut().and_then(|p| p.withheld.take())
    {
        response.body = ResponseBody::Data(data);
    }
    *prior = Some(Prior::from_response(&response));
    response
}
