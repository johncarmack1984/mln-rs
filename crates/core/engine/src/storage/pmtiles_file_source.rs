// A request starts on a thread pool: header, metadata and directories are
// read with range requests through the upstream file source (which handles
// caching and HTTP revalidation), and each step continues on the thread that
// answers the one before. A request's sub-request replaces the one before,
// and goes when the request is cancelled.
//
// The first read takes the archive's first 16 KiB, which hold the header and
// the root directory. A cache-only request reads only the cache, and a miss
// at any step answers with `Reason::NotFound`, as the cache does.

use std::fmt::Write as _;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use mln_wire::json;
use mln_wire::json::{Object as JsonObject, Value as Json};
use parking_lot::Mutex;
use pmtiles::{Compression, Directory, Header, PmtError, TileCoord, TileId, TileType};

use crate::exec::pool::Pool;
use crate::lru::Lru;
use crate::storage::archive_tilejson::archive_tilejson;
use crate::storage::compression::{Decompressor, PlatformDecompressor, is_compressed};
use crate::storage::constants::{FILE_PROTOCOL, PMTILES_PROTOCOL};
use crate::storage::file_source::FileSource;
use crate::storage::request::{Request, Responder};
use crate::storage::resource::{Kind, LoadingMethod, Resource};
use crate::storage::response::{Data, Reason, ResourceError, Response, ResponseBody};

// https://github.com/protomaps/PMTiles/blob/main/spec/v3/spec.md#3-header
const PMTILES_HEADER_OFFSET: u64 = 0;
const PMTILES_HEADER_LENGTH: u64 = 127;
/// The bytes that hold the header and the root directory: the spec keeps
/// both in the first 16 KiB.
const PMTILES_FIRST_READ: u64 = 16_384;
const MAX_DIRECTORY_DEPTH: u32 = 3;

const HEADER_CACHE_CAPACITY: usize = 64;
const METADATA_CACHE_CAPACITY: usize = 64;
const DIRECTORY_CACHE_CAPACITY: usize = 256;

/// Key for a cached PMTiles directory slice.
#[derive(Clone, PartialEq, Eq, Hash)]
struct DirectoryKey {
    url: Arc<str>,
    offset: u64,
    length: u64,
}

/// Parses a version 3 PMTiles header. A compression or a tile type that the
/// spec doesn't define is an error.
fn deserialize_header(s: &[u8]) -> Result<Header, String> {
    if !s.starts_with(b"PMTiles") {
        return Err("not a PMTiles archive".to_owned());
    }
    if s.len() != PMTILES_HEADER_LENGTH as usize || s.get(7) != Some(&0x3) {
        return Err("PMTiles version must be 3".to_owned());
    }
    let header = Header::try_from_bytes(Bytes::copy_from_slice(s)).map_err(|e| match e {
        PmtError::InvalidCompression => "Compression method not supported".to_owned(),
        e => e.to_string(),
    })?;
    let supported = |c: Compression| c == Compression::None || c == Compression::Gzip;
    if !supported(header.internal_compression()) || !supported(header.tile_compression) {
        return Err("Compression method not supported".to_owned());
    }
    Ok(header)
}

/// The tile id of `z/x/y`, or why it has none.
fn zxy_to_tileid(z: u8, x: u32, y: u32) -> Result<TileId, &'static str> {
    TileCoord::new(z, x, y)
        .map(TileId::from)
        .map_err(|_| if z > 31 { "tile zoom exceeds 64-bit limit" } else { "tile x/y outside zoom level bounds" })
}

fn accepts_url(url: &str) -> bool {
    url.starts_with(PMTILES_PROTOCOL)
}

fn extract_url(url: &str) -> Arc<str> {
    Arc::from(&url[PMTILES_PROTOCOL.len().min(url.len())..])
}

/// The inclusive byte range of `length` bytes at `offset`, or `None` if empty
/// or overflowing `u64`.
fn byte_range(offset: u64, length: u64) -> Option<(u64, u64)> {
    Some((offset, offset.checked_add(length.checked_sub(1)?)?))
}

/// How archive metadata/directory reads load: cache-only when the caller asked
/// for cache-only, otherwise cache and network.
fn read_method(requested: LoadingMethod) -> LoadingMethod {
    match requested {
        LoadingMethod::CacheOnly => LoadingMethod::CacheOnly,
        LoadingMethod::NetworkOnly | LoadingMethod::All => LoadingMethod::All,
    }
}

fn err_response(message: impl Into<String>) -> Response {
    Response::error(ResourceError::new(Reason::Other, message))
}

fn wrap_error(prefix: &str, err: &ResourceError) -> Response {
    Response::error(ResourceError::with_retry_after(err.reason, format!("{prefix}: {}", err.message), err.retry_after))
}

/// Sends `response` to the caller. For a `CacheOnly` request, an error at any
/// step means the cache lacks what the request needs, so answer as a cache
/// miss (`Reason::NotFound`).
fn send_answer(responder: &Responder, cache_only: bool, response: Response) {
    if cache_only && response.is_error() {
        responder.send(Response::not_found("PMTiles archive data not in the cache"));
    } else {
        responder.send(response);
    }
}

/// What a PMTiles file source's requests share: the upstream file source,
/// async decompressor, and bounded in-memory parse caches for headers,
/// TileJSON metadata, and directories.
struct State {
    file_source: Arc<dyn FileSource>,
    decompressor: Arc<dyn Decompressor>,
    header_cache: Mutex<Lru<Arc<str>, Arc<Header>>>,
    metadata_cache: Mutex<Lru<Arc<str>, Data>>,
    directory_cache: Mutex<Lru<DirectoryKey, Arc<Directory>>>,
}

impl State {
    fn new(file_source: Arc<dyn FileSource>, decompressor: Arc<dyn Decompressor>) -> Self {
        State {
            file_source,
            decompressor,
            header_cache: Mutex::new(Lru::with_capacity(HEADER_CACHE_CAPACITY)),
            metadata_cache: Mutex::new(Lru::with_capacity(METADATA_CACHE_CAPACITY)),
            directory_cache: Mutex::new(Lru::with_capacity(DIRECTORY_CACHE_CAPACITY)),
        }
    }

    /// Parses and caches a directory slice, deduplicating concurrent loads of
    /// the same `(url, offset, length)`.
    fn store_directory(
        &self,
        url: &Arc<str>,
        offset: u64,
        length: u64,
        directory_data: Vec<u8>,
    ) -> Result<Arc<Directory>, String> {
        let directory = Directory::try_from(Bytes::from(directory_data)).map_err(|e| e.to_string())?;
        let key = DirectoryKey { url: Arc::clone(url), offset, length };
        let mut cache = self.directory_cache.lock();
        if let Some(existing) = cache.get(&key) {
            return Ok(Arc::clone(existing));
        }
        let directory = Arc::new(directory);
        cache.try_insert(key, Arc::clone(&directory), 1);
        Ok(directory)
    }
}

/// Locates the root directory slice inside the initial 16 KiB read, if present.
fn root_directory_slice(header: &Header, first: &[u8]) -> Option<(u64, u64, Range<usize>)> {
    let (offset, length) = (header.root_offset(), header.root_length());
    let end = offset.checked_add(length)?;
    let (start_idx, end_idx) = (usize::try_from(offset).ok()?, usize::try_from(end).ok()?);
    first.get(start_idx..end_idx)?;
    Some((offset, length, start_idx..end_idx))
}

#[derive(Clone)]
struct DirectoryWalk {
    header: Arc<Header>,
    tile_id: TileId,
    offset: u64,
    length: u32,
    depth: u32,
}

#[derive(Clone)]
enum Step {
    Header,
    Metadata { header: Arc<Header>, range: (u64, u64) },
    Directory(DirectoryWalk),
    Done,
}

enum DecompressStep {
    RootDirectory { header: Arc<Header>, offset: u64, length: u64 },
    Metadata(Arc<Header>),
    Directory(DirectoryWalk),
}

enum Next {
    Fetch(Box<(Step, Resource)>),
    Decompress(Box<(DecompressStep, Data, Option<Range<usize>>)>),
    StreamTile(Box<(Arc<Header>, Resource)>),
    Deliver(Response),
    Finish(Response),
    Ignore,
}

impl Next {
    fn fetch(step: Step, sub: Resource) -> Self {
        Next::Fetch(Box::new((step, sub)))
    }

    fn decompress(step: DecompressStep, data: Data, range: Option<Range<usize>>) -> Self {
        Next::Decompress(Box::new((step, data, range)))
    }

    fn stream_tile(header: Arc<Header>, sub: Resource) -> Self {
        Next::StreamTile(Box::new((header, sub)))
    }
}

struct RunnerInner {
    step: Step,
    seq: u64,
    active: Option<Request>,
    cancelled: bool,
}

/// Flat state machine driving one PMTiles request through header, metadata or
/// directory traversal, and final tile byte-range fetch.
struct Runner {
    state: Arc<State>,
    url: Arc<str>,
    resource: Resource,
    responder: Responder,
    inner: Mutex<RunnerInner>,
}

impl Runner {
    fn new(state: Arc<State>, resource: Resource, responder: &Responder) -> Arc<Self> {
        let runner = Arc::new(Runner {
            state,
            url: extract_url(&resource.url),
            resource,
            responder: responder.clone(),
            inner: Mutex::new(RunnerInner { step: Step::Done, seq: 0, active: None, cancelled: false }),
        });
        let cancel_runner = Arc::downgrade(&runner);
        responder.on_cancel(move || {
            if let Some(runner) = cancel_runner.upgrade() {
                runner.cancel();
            }
        });
        runner
    }

    fn cancel(&self) {
        let previous = {
            let mut inner = self.inner.lock();
            inner.cancelled = true;
            inner.step = Step::Done;
            inner.active.take()
        };
        drop(previous);
    }

    fn start(self: &Arc<Self>) {
        if !self.responder.is_cancelled() {
            let next = self.initial_step();
            self.apply(next);
        }
    }

    fn meta_resource(&self, range: (u64, u64)) -> Resource {
        let mut sub = Resource::new(Kind::Source, self.url.as_ref());
        sub.loading_method = read_method(self.resource.loading_method);
        sub.storage_policy = self.resource.storage_policy;
        sub.usage = self.resource.usage;
        sub.data_range = Some(range);
        sub
    }

    fn initial_step(&self) -> Next {
        if self.resource.kind == Kind::Tile && self.resource.tile_data.is_none() {
            return Next::Finish(err_response("tile resource without tile data"));
        }
        let cached = self.state.header_cache.lock().get(self.url.as_ref()).cloned();
        if let Some(header) = cached {
            return self.after_header(header);
        }
        let sub = self.meta_resource((PMTILES_HEADER_OFFSET, PMTILES_HEADER_OFFSET + PMTILES_FIRST_READ - 1));
        Next::fetch(Step::Header, sub)
    }

    fn apply(self: &Arc<Self>, next: Next) {
        match next {
            Next::Ignore => {}
            Next::Deliver(response) => self.send_answer(response),
            Next::Finish(response) => {
                let previous = {
                    let mut inner = self.inner.lock();
                    inner.step = Step::Done;
                    inner.active.take()
                };
                drop(previous);
                self.send_answer(response);
            }
            Next::Fetch(boxed) => {
                let (step, sub) = *boxed;
                let (seq, previous) = {
                    let mut inner = self.inner.lock();
                    if inner.cancelled || self.responder.is_cancelled() {
                        return;
                    }
                    inner.seq = inner.seq.wrapping_add(1);
                    inner.step = step;
                    (inner.seq, inner.active.take())
                };
                drop(previous);

                let runner = Arc::clone(self);
                let (request, responder) = Request::new(move |response| {
                    runner.on_response(seq, response);
                });
                {
                    let mut inner = self.inner.lock();
                    if inner.cancelled || inner.seq != seq || self.responder.is_cancelled() {
                        drop(request);
                        return;
                    }
                    inner.active = Some(request);
                }
                self.state.file_source.load(&sub, responder);
            }
            Next::Decompress(boxed) => {
                let (step, data, range) = *boxed;
                let (seq, previous) = {
                    let mut inner = self.inner.lock();
                    if inner.cancelled || self.responder.is_cancelled() {
                        return;
                    }
                    inner.seq = inner.seq.wrapping_add(1);
                    inner.step = Step::Done;
                    (inner.seq, inner.active.take())
                };
                drop(previous);

                let runner = Arc::clone(self);
                let slice = match range {
                    Some(range) => &data[range],
                    None => data.as_slice(),
                };
                self.state.decompressor.decompress(
                    slice,
                    Box::new(move |result| {
                        runner.on_decompressed(seq, step, result);
                    }),
                );
            }
            Next::StreamTile(boxed) => {
                let (header, sub) = *boxed;
                let previous = {
                    let mut inner = self.inner.lock();
                    if inner.cancelled || self.responder.is_cancelled() {
                        return;
                    }
                    inner.step = Step::Done;
                    inner.active.take()
                };
                drop(previous);

                let stream = Arc::new(TileStream {
                    state: Arc::clone(&self.state),
                    header,
                    responder: self.responder.clone(),
                    cache_only: self.resource.loading_method == LoadingMethod::CacheOnly,
                    latest: AtomicU64::new(0),
                });
                let (request, responder) = Request::new(move |response| {
                    stream.on_response(response);
                });
                // Transfer ownership of the upstream tile request to the caller's
                // cancel hook (replacing `Runner`'s); Phase 1 is complete.
                self.responder.on_cancel(move || drop(request));
                if !self.responder.is_cancelled() {
                    self.state.file_source.load(&sub, responder);
                }
            }
        }
    }

    fn on_decompressed(self: &Arc<Self>, seq: u64, step: DecompressStep, result: Result<Vec<u8>, String>) {
        {
            let inner = self.inner.lock();
            if inner.cancelled || inner.seq != seq || self.responder.is_cancelled() {
                return;
            }
        }
        let next = match step {
            DecompressStep::RootDirectory { header, offset, length } => {
                // One that doesn't decompress or parse is left for its own
                // directory read, which reports why.
                if let Ok(directory) = result {
                    let _ = self.state.store_directory(&self.url, offset, length, directory);
                }
                self.after_header(header)
            }
            DecompressStep::Metadata(header) => match result {
                Ok(bytes) => self.finish_metadata(&header, &bytes),
                Err(e) => Next::Finish(err_response(format!("Error decompressing PMTiles metadata: {e}"))),
            },
            DecompressStep::Directory(walk) => match result {
                Ok(directory_data) => self.finish_directory(walk, directory_data),
                Err(e) => Next::Finish(err_response(format!("Error decompressing PMTiles directory: {e}"))),
            },
        };
        self.apply(next);
    }

    fn send_answer(&self, response: Response) {
        send_answer(&self.responder, self.resource.loading_method == LoadingMethod::CacheOnly, response);
    }

    fn on_response(self: &Arc<Self>, seq: u64, response: Response) {
        let step = {
            let inner = self.inner.lock();
            if inner.cancelled || inner.seq != seq {
                return;
            }
            inner.step.clone()
        };
        let next = match step {
            Step::Header => self.on_header_response(response),
            Step::Metadata { header, range } => self.on_metadata_response(header, range, response),
            Step::Directory(walk) => self.on_directory_response(walk, response),
            Step::Done => Next::Ignore,
        };
        self.apply(next);
    }

    /// Reports an upstream error from a preliminary read (header, metadata, or
    /// directory). Transient errors keep the upstream request alive so
    /// `OnlineFileSource`'s scheduled retry can still complete the step.
    fn upstream_error(&self, reason: Reason, response: Response) -> Next {
        if self.resource.loading_method != LoadingMethod::CacheOnly && reason.retries() {
            Next::Deliver(response)
        } else {
            Next::Finish(response)
        }
    }

    fn on_header_response(&self, response: Response) -> Next {
        match response.body {
            ResponseBody::Error(e) => {
                let mut message = format!("Error fetching PMTiles header: {}", e.message);
                if e.message.is_empty() && e.reason == Reason::NotFound {
                    if let Some(path) = self.url.strip_prefix(FILE_PROTOCOL) {
                        let _ = write!(message, "path not found: {path}");
                    } else {
                        let _ = write!(message, "url not found: {}", self.url);
                    }
                }
                self.upstream_error(
                    e.reason,
                    Response::error(ResourceError::with_retry_after(e.reason, message, e.retry_after)),
                )
            }
            ResponseBody::NotModified => Next::Ignore,
            ResponseBody::Data(ref data) => {
                let slice = &data[..data.len().min(PMTILES_HEADER_LENGTH as usize)];
                let header = match deserialize_header(slice) {
                    Ok(header) => header,
                    Err(e) => return Next::Finish(err_response(format!("Error parsing PMTiles header: {e}"))),
                };
                let header = {
                    let mut cache = self.state.header_cache.lock();
                    if let Some(existing) = cache.get(self.url.as_ref()) {
                        Arc::clone(existing)
                    } else {
                        let header = Arc::new(header);
                        cache.try_insert(Arc::clone(&self.url), Arc::clone(&header), 1);
                        header
                    }
                };
                if let Some((offset, length, range)) = root_directory_slice(&header, data) {
                    if header.internal_compression() == Compression::Gzip {
                        return Next::decompress(
                            DecompressStep::RootDirectory { header, offset, length },
                            Arc::clone(data),
                            Some(range),
                        );
                    }
                    let _ = self.state.store_directory(&self.url, offset, length, data[range].to_vec());
                }
                self.after_header(header)
            }
            ResponseBody::NoContent | ResponseBody::AbsentTile => {
                Next::Finish(err_response("PMTiles header response has no data"))
            }
        }
    }

    fn after_header(&self, header: Arc<Header>) -> Next {
        if self.resource.kind != Kind::Tile {
            let cached = self.state.metadata_cache.lock().get(self.url.as_ref()).cloned();
            if let Some(bytes) = cached {
                return Next::Finish(Response::ok(bytes));
            }
            if header.metadata_length() == 0 {
                return self.finish_metadata(&header, &[]);
            }
            let Some(range) = byte_range(header.metadata_offset(), header.metadata_length()) else {
                return Next::Finish(err_response("PMTiles metadata range overflows"));
            };
            return Next::fetch(Step::Metadata { header, range }, self.meta_resource(range));
        }

        let Some(tile_data) = &self.resource.tile_data else {
            return Next::Finish(err_response("tile resource without tile data"));
        };
        if tile_data.z < header.min_zoom || tile_data.z > header.max_zoom {
            return Next::Finish(Response::absent_tile());
        }
        let tile_id = match zxy_to_tileid(tile_data.z, tile_data.x, tile_data.y) {
            Ok(tile_id) => tile_id,
            Err(e) => return Next::Finish(err_response(format!("Invalid tile: {e}"))),
        };
        let Ok(length) = u32::try_from(header.root_length()) else {
            return Next::Finish(err_response("Error fetching PMTiles tile: root directory too long"));
        };
        let offset = header.root_offset();
        self.walk_directories(DirectoryWalk { header, tile_id, offset, length, depth: 0 })
    }

    fn on_metadata_response(&self, header: Arc<Header>, range: (u64, u64), response: Response) -> Next {
        match response.body {
            ResponseBody::Error(e) => self.upstream_error(e.reason, wrap_error("Error fetching PMTiles metadata", &e)),
            ResponseBody::NotModified => Next::Ignore,
            ResponseBody::Data(data) => {
                if header.internal_compression() == Compression::Gzip {
                    Next::decompress(DecompressStep::Metadata(header), data, None)
                } else {
                    self.finish_metadata(&header, &data)
                }
            }
            ResponseBody::NoContent | ResponseBody::AbsentTile => Next::Finish(err_response(format!(
                "PMTiles metadata response has no data (range={}-{})",
                range.0, range.1
            ))),
        }
    }

    fn finish_metadata(&self, header: &Header, data: &[u8]) -> Next {
        // The header's members win over the metadata's, which may be stale or
        // name another tile URL.
        let members = [
            ("tiles", json!([format!("{PMTILES_PROTOCOL}{}", self.url)])),
            ("minzoom", json!(header.min_zoom)),
            ("maxzoom", json!(header.max_zoom)),
            ("bounds", json!([header.min_longitude, header.min_latitude, header.max_longitude, header.max_latitude])),
            ("center", json!([header.center_longitude, header.center_latitude, header.center_zoom])),
        ];
        let encoding = (header.tile_type == TileType::Mlt).then(|| ("encoding", json!("mlt")));
        let metadata = if data.is_empty() {
            JsonObject::new()
        } else {
            match json::parse_bytes(data) {
                Ok(Json::Object(metadata)) => metadata,
                Ok(_) => return Next::Finish(err_response("Error parsing PMTiles metadata: not a JSON object")),
                Err(e) => return Next::Finish(err_response(format!("Error parsing PMTiles metadata: {e}"))),
            }
        };
        let tilejson = archive_tilejson(members.into_iter().chain(encoding), metadata);
        let bytes = Arc::new(tilejson.into_bytes());
        self.state.metadata_cache.lock().try_insert(Arc::clone(&self.url), Arc::clone(&bytes), 1);
        Next::Finish(Response::ok(bytes))
    }

    fn walk_directories(&self, mut walk: DirectoryWalk) -> Next {
        loop {
            if walk.depth > MAX_DIRECTORY_DEPTH {
                return Next::Finish(err_response(
                    "Error fetching PMTiles tile address: Maximum directory depth exceeded",
                ));
            }
            let key = DirectoryKey { url: Arc::clone(&self.url), offset: walk.offset, length: u64::from(walk.length) };
            let Some(directory) = self.state.directory_cache.lock().get(&key).cloned() else {
                let Some(range) = byte_range(walk.offset, u64::from(walk.length)) else {
                    return Next::Finish(err_response(format!(
                        "Invalid PMTiles directory range: {} bytes at {}",
                        walk.length, walk.offset
                    )));
                };
                return Next::fetch(Step::Directory(walk), self.meta_resource(range));
            };
            let Some(entry) = directory.find_tile_id(walk.tile_id).copied() else {
                return Next::Finish(Response::absent_tile());
            };
            let base = if entry.run_length() > 0 { walk.header.data_offset() } else { walk.header.leaf_offset() };
            let Some(entry_offset) = base.checked_add(entry.offset()) else {
                return Next::Finish(err_response("Error fetching PMTiles tile address: entry offset overflows"));
            };
            if entry.run_length() > 0 {
                return self.fetch_tile(walk.header, entry_offset, entry.length());
            }
            walk.offset = entry_offset;
            walk.length = entry.length();
            walk.depth += 1;
        }
    }

    fn on_directory_response(&self, walk: DirectoryWalk, response: Response) -> Next {
        match response.body {
            ResponseBody::Error(e) => self.upstream_error(e.reason, wrap_error("Error fetching PMTiles directory", &e)),
            ResponseBody::NotModified => Next::Ignore,
            ResponseBody::Data(data) => {
                if walk.header.internal_compression() == Compression::Gzip {
                    Next::decompress(DecompressStep::Directory(walk), data, None)
                } else {
                    self.finish_directory(walk, data.to_vec())
                }
            }
            ResponseBody::NoContent | ResponseBody::AbsentTile => {
                Next::Finish(err_response("PMTiles directory response has no data"))
            }
        }
    }

    fn finish_directory(&self, walk: DirectoryWalk, directory_data: Vec<u8>) -> Next {
        match self.state.store_directory(&self.url, walk.offset, u64::from(walk.length), directory_data) {
            Ok(_) => self.walk_directories(walk),
            Err(e) => Next::Finish(err_response(format!("Error parsing PMTiles directory: {e}"))),
        }
    }

    fn fetch_tile(&self, header: Arc<Header>, offset: u64, length: u32) -> Next {
        let Some(range) = byte_range(offset, u64::from(length)) else {
            return Next::Finish(err_response("Error fetching PMTiles tile: range overflows"));
        };
        let mut sub = Resource::new(Kind::Source, self.url.as_ref());
        sub.loading_method = self.resource.loading_method;
        sub.storage_policy = self.resource.storage_policy;
        sub.usage = self.resource.usage;
        sub.prior = self.resource.prior.clone();
        sub.minimum_update_interval = self.resource.minimum_update_interval;
        sub.priority = self.resource.priority;
        sub.order = self.resource.order.clone();
        sub.data_range = Some(range);
        Next::stream_tile(header, sub)
    }
}

/// Forwards upstream tile range responses (including later revalidations) to
/// the caller, inflating compressed payloads asynchronously while ensuring an
/// earlier in-flight decompression cannot overwrite a newer response.
struct TileStream {
    state: Arc<State>,
    header: Arc<Header>,
    responder: Responder,
    cache_only: bool,
    latest: AtomicU64,
}

impl TileStream {
    fn on_response(self: &Arc<Self>, response: Response) {
        if self.responder.is_cancelled() {
            return;
        }
        let generation = self.latest.fetch_add(1, Ordering::AcqRel) + 1;
        let Response { body, modified, etag, caching, no_store, total_size } = response;
        match body {
            ResponseBody::Error(e) => {
                send_answer(&self.responder, self.cache_only, wrap_error("Error fetching PMTiles tile", &e));
            }
            ResponseBody::NotModified => {
                send_answer(
                    &self.responder,
                    self.cache_only,
                    Response { body: ResponseBody::NotModified, modified, etag, caching, no_store, total_size },
                );
            }
            // Support uncompressed tiles even when the archive header says gzip.
            ResponseBody::Data(data) if self.header.tile_compression == Compression::Gzip && is_compressed(&data) => {
                let stream = Arc::clone(self);
                self.state.decompressor.decompress(
                    &data,
                    Box::new(move |result| {
                        if stream.responder.is_cancelled() || stream.latest.load(Ordering::Acquire) != generation {
                            return;
                        }
                        let response = match result {
                            Ok(decompressed) => Response {
                                body: ResponseBody::Data(Arc::new(decompressed)),
                                modified,
                                etag,
                                caching,
                                no_store,
                                total_size,
                            },
                            Err(e) => err_response(format!("Error decompressing PMTiles tile: {e}")),
                        };
                        send_answer(&stream.responder, stream.cache_only, response);
                    }),
                );
            }
            ResponseBody::Data(data) => {
                send_answer(
                    &self.responder,
                    self.cache_only,
                    Response { body: ResponseBody::Data(data), modified, etag, caching, no_store, total_size },
                );
            }
            ResponseBody::NoContent | ResponseBody::AbsentTile => {
                send_answer(
                    &self.responder,
                    self.cache_only,
                    err_response("Error fetching PMTiles tile: response has no data"),
                );
            }
        }
    }
}

/// The `Pmtiles` file source: `pmtiles://` URLs of local or remote archives.
pub(crate) struct PMTilesFileSource {
    state: Arc<State>,
    pool: Pool,
}

impl PMTilesFileSource {
    /// A PMTiles file source that reads archives through `archives`, and
    /// starts its requests on `pool`.
    #[must_use]
    pub(crate) fn new(archives: Arc<dyn FileSource>, pool: Pool) -> Self {
        PMTilesFileSource { state: Arc::new(State::new(archives, Arc::new(PlatformDecompressor))), pool }
    }

    #[cfg(test)]
    fn with_decompressor(archives: Arc<dyn FileSource>, decompressor: Arc<dyn Decompressor>, pool: Pool) -> Self {
        PMTilesFileSource { state: Arc::new(State::new(archives, decompressor)), pool }
    }
}

impl FileSource for PMTilesFileSource {
    fn load(&self, resource: &Resource, responder: Responder) {
        let runner = Runner::new(Arc::clone(&self.state), resource.clone(), &responder);
        self.pool.spawn(move || runner.start());
    }

    fn can_request(&self, resource: &Resource) -> bool {
        accepts_url(&resource.url)
    }

    fn supports_cache_only(&self) -> bool {
        self.state.file_source.supports_cache_only()
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use mln_style::tileset::Scheme;

    use super::*;
    use crate::storage::chrono::Timestamp;
    use crate::storage::compression::decompress;
    use crate::storage::local_file_request::read_file;
    use crate::storage::resource::{Prior, Priority, TileFormat};
    use crate::storage::response::Caching;
    use crate::storage::stub_file_source::{ResponseType, StubFileSource};

    /// Holds the archive's reads until the test answers them.
    struct Held(Arc<StubFileSource>);

    impl Held {
        /// The reads waiting, as their ranges and loading methods.
        fn waiting(&self) -> Vec<((u64, u64), LoadingMethod)> {
            self.0.held().into_iter().map(|res| (res.data_range.unwrap(), res.loading_method)).collect()
        }

        /// Answers the reads waiting from the archive, or with `error`.
        fn answer(&self, error: Option<Reason>) {
            for (resource, responder) in self.0.take_held() {
                let response = match error {
                    Some(reason) => Response::error(ResourceError::new(reason, "down")),
                    None => Response::ok(Arc::new(read_file(&path(), resource.data_range).unwrap())),
                };
                responder.send(response);
            }
        }
    }

    fn path() -> std::path::PathBuf {
        crate::storage::tests::fixture("storage/pmtiles/geography-class-png.pmtiles")
    }

    fn archive_url() -> String {
        format!("{PMTILES_PROTOCOL}{FILE_PROTOCOL}{}", path().display())
    }

    type Answers = Arc<Mutex<Vec<Response>>>;

    /// Runs `resource` synchronously on the current thread so held sub-requests
    /// can be inspected deterministically.
    fn start_sync(source: &PMTilesFileSource, resource: Resource) -> (Request, Answers) {
        let answers = Answers::default();
        let saved = Arc::clone(&answers);
        let (request, responder) = Request::new(move |response| saved.lock().push(response));
        let runner = Runner::new(Arc::clone(&source.state), resource, &responder);
        runner.start();
        (request, answers)
    }

    fn request_tile(source: &PMTilesFileSource, x: u32, y: u32, method: LoadingMethod) -> (Request, Answers) {
        let resource = Resource::tile(&archive_url(), 1.0, x, y, 1, Scheme::Xyz, TileFormat::Image, method);
        start_sync(source, resource)
    }

    fn source() -> (Held, PMTilesFileSource) {
        let held = Arc::new(StubFileSource::new(ResponseType::Manual));
        let file_source: Arc<dyn FileSource> = Arc::<StubFileSource>::clone(&held);
        (Held(held), PMTilesFileSource::new(file_source, crate::storage::tests::pool()))
    }

    /// A tile reads the header and the root directory in one read of the
    /// archive's first 16 KiB, then its own range.
    #[test]
    fn a_tile_reads_the_header_and_root_directory_at_once() {
        let (held, source) = source();
        let (_request, answers) = request_tile(&source, 0, 0, LoadingMethod::All);
        assert_eq!(held.waiting(), [((0, 16_383), LoadingMethod::All)]);
        held.answer(None);
        let tile = held.waiting();
        assert!(matches!(tile[..], [((first, _), _)] if first > 16_383), "the tile's range, not a directory: {tile:?}");
        held.answer(None);
        assert!(answers.lock()[0].data().is_some());
    }

    /// A cache-only request reads only the cache, at every step, and a miss
    /// there answers as a cache miss (`Reason::NotFound`).
    #[test]
    fn a_cache_only_request_reads_only_the_cache() {
        let (held, archive) = source();
        let (_request, answers) = request_tile(&archive, 0, 0, LoadingMethod::CacheOnly);
        assert_eq!(held.waiting(), [((0, 16_383), LoadingMethod::CacheOnly)]);
        held.answer(None);
        let tile = held.waiting();
        assert!(matches!(tile[..], [((first, _), LoadingMethod::CacheOnly)] if first > 16_383), "{tile:?}");
        held.answer(Some(Reason::NotFound));
        let answers = answers.lock();
        assert_eq!(answers[0].error_ref().map(|error| error.reason), Some(Reason::NotFound));

        let (held, archive) = source();
        let (_request, answers) = request_tile(&archive, 0, 0, LoadingMethod::CacheOnly);
        let (_, responder) = held.0.take_newest().unwrap();
        responder.send(Response::no_content());
        let answers = answers.lock();
        assert_eq!(answers[0].error_ref().map(|error| error.reason), Some(Reason::NotFound));
    }

    /// A directory stored again keeps its one place in the order, and the
    /// directory used most recently stays when capacity is exceeded.
    #[test]
    fn a_directory_goes_once_the_cache_has_used_the_others_since() {
        let (_, source) = source();
        let archive = std::fs::read(path()).unwrap();
        let header = deserialize_header(&archive[..PMTILES_HEADER_LENGTH as usize]).unwrap();
        let (offset, length) = (header.root_offset() as usize, header.root_length() as usize);
        let mut root = archive[offset..offset + length].to_vec();
        if header.internal_compression() == Compression::Gzip {
            root = decompress(&root).unwrap();
        }
        let state = &source.state;
        let url: Arc<str> = Arc::from("archive");
        let store = |at: u64| state.store_directory(&url, at, 1, root.clone()).unwrap();
        let key = |at: u64| DirectoryKey { url: Arc::clone(&url), offset: at, length: 1 };
        let first = store(0);
        assert!(Arc::ptr_eq(&first, &store(0)), "stored again, it's the one held");
        store(1);
        for at in 2..DIRECTORY_CACHE_CAPACITY as u64 {
            store(at);
        }
        assert!(state.directory_cache.lock().get(&key(0)).is_some(), "stored twice, listed once");
        store(DIRECTORY_CACHE_CAPACITY as u64);
        let mut cache = state.directory_cache.lock();
        assert!(cache.get(&key(1)).is_none(), "the least recently used went");
        assert!(cache.get(&key(0)).is_some(), "used since, it stays");
    }

    /// A tile request forwards its caching validators, update interval, and
    /// priority to the archive's byte-range request, and forwards full caching
    /// metadata and 304 responses back to the caller.
    #[test]
    fn a_tile_forwards_caching_validators_and_not_modified() {
        let (held, archive) = source();
        let prior_caching = Caching { expires: Some(Timestamp::from_secs(2000)), must_revalidate: true };
        let prior_modified = Some(Timestamp::from_secs(1000));
        let mut resource =
            Resource::tile(&archive_url(), 1.0, 0, 0, 1, Scheme::Xyz, TileFormat::Image, LoadingMethod::NetworkOnly);
        resource.prior = Some(Prior {
            modified: prior_modified,
            etag: Some("\"v1\"".to_owned()),
            caching: prior_caching,
            withheld: None,
        });
        resource.minimum_update_interval = Duration::from_secs(60);
        resource.priority = Priority::Low;

        let (_req, answers) = start_sync(&archive, resource);
        // Header + root directory read first (does not carry tile validators).
        held.answer(None);

        let (tile_resource, tile_responder) = held.0.take_newest().unwrap();
        let prior = tile_resource.prior.as_ref().expect("tile range request carries prior");
        assert_eq!(prior.caching, prior_caching);
        assert_eq!(prior.modified, prior_modified);
        assert_eq!(prior.etag.as_deref(), Some("\"v1\""));
        assert_eq!(tile_resource.minimum_update_interval, Duration::from_secs(60));
        assert_eq!(tile_resource.priority, Priority::Low);

        let renewed = Caching { expires: Some(Timestamp::from_secs(3000)), must_revalidate: true };
        let mut not_modified = Response::not_modified();
        not_modified.caching = renewed;
        not_modified.etag = Some("\"v1\"".to_owned());
        tile_responder.send(not_modified);

        let answers = answers.lock();
        assert_eq!(answers.len(), 1);
        assert!(answers[0].is_not_modified());
        assert_eq!(answers[0].caching, renewed);
        assert_eq!(answers[0].etag.as_deref(), Some("\"v1\""));
    }

    /// Dropping the caller's request cancels any in-flight sub-request.
    #[test]
    fn cancelling_request_drops_in_flight_sub_request() {
        let (held, archive) = source();
        let (request, answers) = request_tile(&archive, 0, 0, LoadingMethod::All);
        assert_eq!(held.waiting().len(), 1);
        drop(request);
        held.answer(None);
        assert!(answers.lock().is_empty());
        assert_eq!(held.waiting(), []);
    }

    /// A transient error on the header read reports the error to the caller
    /// without cancelling the upstream request, so a later retry completes the
    /// tile load.
    #[test]
    fn transient_header_error_preserves_upstream_retry() {
        let (held, archive) = source();
        let (_request, answers) = request_tile(&archive, 0, 0, LoadingMethod::All);
        let (sub, responder) = held.0.take_newest().unwrap();
        responder.send(Response::error(ResourceError::new(Reason::Connection, "offline")));
        assert!(!responder.is_cancelled());
        assert_eq!(answers.lock().len(), 1);
        assert_eq!(answers.lock()[0].error_ref().map(|e| e.reason), Some(Reason::Connection));

        let archive_bytes = std::fs::read(path()).unwrap();
        let (start, end) = sub.data_range.unwrap();
        let slice = archive_bytes[start as usize..=(end as usize).min(archive_bytes.len() - 1)].to_vec();
        responder.send(Response::ok(Arc::new(slice)));
        // Tile range request now follows on the same runner.
        held.answer(None);
        let answers = answers.lock();
        assert_eq!(answers.len(), 2);
        assert!(answers[1].data().is_some());
    }

    /// Holds async decompressions so tests can drive completion order and
    /// cancellation deterministically without a browser event loop.
    #[derive(Default)]
    struct ManualDecompressor {
        pending: Mutex<std::collections::VecDeque<(Vec<u8>, crate::storage::compression::DecompressCallback)>>,
    }

    impl ManualDecompressor {
        fn len(&self) -> usize {
            self.pending.lock().len()
        }

        fn inflate_next(&self) {
            let (raw, then) = self.pending.lock().pop_front().expect("pending decompression");
            then(decompress(&raw));
        }

        fn finish_first(&self, result: Result<Vec<u8>, String>) {
            let (_, then) = self.pending.lock().pop_front().expect("pending decompression");
            then(result);
        }

        fn finish_last(&self, result: Result<Vec<u8>, String>) {
            let (_, then) = self.pending.lock().pop_back().expect("pending decompression");
            then(result);
        }
    }

    impl Decompressor for ManualDecompressor {
        fn decompress(&self, raw: &[u8], then: crate::storage::compression::DecompressCallback) {
            self.pending.lock().push_back((raw.to_vec(), then));
        }
    }

    fn manual_source() -> (Held, Arc<ManualDecompressor>, PMTilesFileSource) {
        let held = Arc::new(StubFileSource::new(ResponseType::Manual));
        let file_source: Arc<dyn FileSource> = Arc::<StubFileSource>::clone(&held);
        let decompressor = Arc::new(ManualDecompressor::default());
        let source = PMTilesFileSource::with_decompressor(
            file_source,
            Arc::<ManualDecompressor>::clone(&decompressor),
            crate::storage::tests::pool(),
        );
        (Held(held), decompressor, source)
    }

    /// Dropping the caller's request while an async decompression is in flight
    /// stops the runner from issuing further reads or delivering an answer.
    #[test]
    fn cancelling_request_during_async_decompression_stops_progress() {
        let (held, decompressor, archive) = manual_source();
        let (request, answers) = request_tile(&archive, 0, 0, LoadingMethod::All);
        held.answer(None);
        assert_eq!(decompressor.len(), 1);

        drop(request);
        decompressor.inflate_next();

        assert_eq!(held.waiting(), []);
        assert!(answers.lock().is_empty());
    }

    /// If decompressing the opportunistic root directory slice from the first
    /// 16 KiB read fails asynchronously, the runner falls back to fetching the
    /// root directory explicitly.
    #[test]
    fn failed_async_root_directory_decompression_falls_back_to_directory_read() {
        let (held, decompressor, archive) = manual_source();
        let (_request, answers) = request_tile(&archive, 0, 0, LoadingMethod::All);
        held.answer(None);
        assert_eq!(decompressor.len(), 1);

        decompressor.finish_first(Err("corrupt".to_owned()));

        let waiting = held.waiting();
        assert_eq!(waiting.len(), 1);
        assert!(waiting[0].0.0 < 16_384, "explicit root directory read: {waiting:?}");
        held.answer(None);
        assert_eq!(decompressor.len(), 1);
        decompressor.inflate_next();
        // Now the tile range fetch is queued.
        let tile = held.waiting();
        assert!(matches!(tile[..], [((first, _), _)] if first > 16_383), "{tile:?}");
        held.answer(None);
        assert!(answers.lock()[0].data().is_some());
    }

    /// A newer tile response arriving while an earlier compressed tile is still
    /// decompressing supersedes it so stale bytes never overwrite fresher data.
    #[test]
    fn newer_tile_response_supersedes_earlier_in_flight_decompression() {
        let (held, decompressor, archive) = manual_source();
        let (_request, answers) = request_tile(&archive, 0, 0, LoadingMethod::All);

        // Answer header + root directory with tile_compression = Gzip (2).
        let mut archive_bytes = std::fs::read(path()).unwrap();
        archive_bytes[98] = 2;
        let (sub, header_responder) = held.0.take_newest().unwrap();
        let (start, end) = sub.data_range.unwrap();
        header_responder.send(Response::ok(Arc::new(archive_bytes[start as usize..=end as usize].to_vec())));
        decompressor.inflate_next();

        let (_, tile_responder) = held.0.take_newest().unwrap();
        // Two compressed tile payloads (gzip magic header) delivered back to back.
        let gzip_placeholder = Arc::new(vec![0x1f, 0x8b, 0x08, 0x00]);
        tile_responder.send(Response::ok(Arc::clone(&gzip_placeholder)));
        tile_responder.send(Response::ok(gzip_placeholder));
        assert_eq!(decompressor.len(), 2);

        // Complete the newer response first, then the older one.
        decompressor.finish_last(Ok(b"fresh".to_vec()));
        decompressor.finish_first(Ok(b"stale".to_vec()));

        let answers = answers.lock();
        assert_eq!(answers.len(), 1);
        assert_eq!(answers[0].data().map(|d| d.as_slice()), Some(b"fresh".as_slice()));
    }
}
