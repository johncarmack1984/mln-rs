//! A video's bytes, read through the map's storage.

use std::io;
use std::mem::MaybeUninit;
use std::sync::Arc;

use parking_lot::{Condvar, Mutex};

use crate::storage::chrono::{Timestamp, now};
use crate::storage::response::Reason;
use crate::storage::{Data, FileSource, LoadingMethod, Request, Resource, Response};

/// The bytes a chunk read asks for. Players read a little at a time, so each
/// chunk serves many reads, and the cache keys chunks of fixed ranges.
const CHUNK_SIZE: u64 = 512 * 1024;
/// The chunks kept in memory, most recently read last.
const CACHED_CHUNKS: usize = 8;

/// A video resource that players read like a file, from any thread but the
/// map's, in aligned chunks fetched through a [`FileSource`] with range
/// requests. Treating the URL as a `Kind::Source` resource applies the map's
/// URL transforms, header rules, provider routes and cache to video too.
///
/// The first read selects the live resource or, if unavailable, the cached
/// copy for the entire session. A change in validators or length fails the
/// read. A provider without validators must keep its bytes stable.
pub struct ByteSource {
    file_source: Arc<dyn FileSource>,
    url: String,
    state: Arc<Mutex<State>>,
    wake: Arc<Condvar>,
}

/// Ranges already handed to the decoder cannot be replaced. Every later
/// range must come from the same source and agree with its validators.
#[derive(PartialEq, Eq)]
struct Version {
    method: LoadingMethod,
    etag: Option<String>,
    modified: Option<Timestamp>,
}

enum FetchState {
    Pending,
    Ready(Response),
    Dropped,
}

#[derive(Default)]
struct State {
    version: Option<Version>,
    size: Option<u64>,
    cancelled: bool,
    generation: u64,
    chunks: Vec<(u64, Data)>,
    next_fetch: u64,
    in_flight: Vec<(u64, FetchState)>,
}

impl State {
    fn interrupted(&self, generation: Option<u64>) -> bool {
        self.cancelled || generation.is_some_and(|g| g != self.generation)
    }

    fn get_chunk(&mut self, index: u64) -> Option<Data> {
        let pos = self.chunks.iter().position(|(cached, _)| *cached == index)?;
        let entry = self.chunks.remove(pos);
        let data = Arc::clone(&entry.1);
        self.chunks.push(entry);
        Some(data)
    }

    fn put_chunk(&mut self, index: u64, data: &Data) {
        self.chunks.retain(|(cached, _)| *cached != index);
        if !data.is_empty() {
            if self.chunks.len() == CACHED_CHUNKS {
                self.chunks.remove(0);
            }
            self.chunks.push((index, Arc::clone(data)));
        }
    }
}

/// Signals a waiting `fetch()` whether its responder replies or drops early.
struct Pending(Option<(u64, Arc<Mutex<State>>, Arc<Condvar>)>);

impl Pending {
    fn finish(&mut self, result: FetchState) {
        if let Some((id, state, wake)) = self.0.take()
            && let Some((_, slot)) = state.lock().in_flight.iter_mut().find(|(k, _)| *k == id)
        {
            *slot = result;
            wake.notify_all();
        }
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        self.finish(FetchState::Dropped);
    }
}

impl std::fmt::Debug for ByteSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ByteSource").finish_non_exhaustive()
    }
}

fn interrupted() -> io::Error {
    io::Error::new(io::ErrorKind::Interrupted, "the video read was cancelled")
}

/// A queued read. A seek can interrupt it before or during a storage request.
pub struct ByteRead {
    source: Arc<ByteSource>,
    generation: u64,
}

impl ByteRead {
    /// Reads across chunks until the buffer is full or the video ends.
    ///
    /// # Errors
    ///
    /// Storage failed, or the read was cancelled.
    pub fn read_full_uninit(&self, offset: u64, buf: &mut [MaybeUninit<u8>]) -> io::Result<usize> {
        self.source.fill(offset, buf.len(), Some(self.generation), |start, bytes| {
            buf[start..start + bytes.len()].write_copy_of_slice(bytes);
        })
    }
}

impl ByteSource {
    /// Reserves a read that [`Self::cancel_pending`] can interrupt, even
    /// while the decoder has it queued behind another read.
    #[must_use]
    pub fn begin_read(self: &Arc<Self>) -> ByteRead {
        ByteRead { source: Arc::clone(self), generation: self.state.lock().generation }
    }

    /// Interrupts outstanding [`ByteRead`]s, preserving the cached chunks
    /// and the pinned resource version for subsequent reads.
    pub fn cancel_pending(&self) {
        let mut state = self.state.lock();
        state.generation = state.generation.wrapping_add(1);
        self.wake.notify_all();
    }

    #[must_use]
    pub fn new(file_source: Arc<dyn FileSource>, url: impl Into<String>) -> ByteSource {
        ByteSource { file_source, url: url.into(), state: Arc::new(Mutex::default()), wake: Arc::new(Condvar::new()) }
    }

    #[must_use]
    pub fn url(&self) -> &str {
        &self.url
    }

    /// The resource's size in bytes, or `None` when storage supplies no
    /// length and the end hasn't been read yet.
    ///
    /// # Errors
    ///
    /// The resource's first chunk failed to load, or the source was cancelled.
    pub fn size(&self) -> io::Result<Option<u64>> {
        {
            let state = self.state.lock();
            if state.cancelled {
                return Err(interrupted());
            }
            if state.version.is_some() || state.size.is_some() {
                return Ok(state.size);
            }
        }
        self.chunk(0, None)?;
        Ok(self.state.lock().size)
    }

    /// The resource's total size in bytes, stepping through chunks if storage
    /// couldn't report it up front. Returns `Ok(None)` if `is_cancelled` fires
    /// before the end is reached.
    ///
    /// # Errors
    ///
    /// A chunk failed to load, or the source was cancelled.
    pub fn resolve_size(&self, is_cancelled: impl Fn() -> bool) -> io::Result<Option<u64>> {
        if is_cancelled() {
            return Ok(None);
        }
        if let Some(size) = self.size()? {
            return Ok(Some(size));
        }
        let mut index = 0;
        loop {
            if is_cancelled() {
                return Ok(None);
            }
            let chunk = self.chunk(index, None)?;
            let mut state = self.state.lock();
            if chunk.is_empty() {
                // A sequential scan can also recognize an exact chunk boundary.
                state.size.get_or_insert(index.saturating_mul(CHUNK_SIZE));
            }
            if state.size.is_some() {
                return Ok(state.size);
            }
            index += 1;
        }
    }

    /// Reads bytes from `offset` into `buf`, as many as the chunk at
    /// `offset` has: zero at the end of the resource. It blocks until the
    /// chunk arrives, so it must not run on the map's thread.
    ///
    /// # Errors
    ///
    /// The chunk failed to load, or the source was cancelled.
    pub fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
        let Some((chunk, start, count)) = self.read_slice(offset, buf.len(), None)? else {
            return Ok(0);
        };
        buf[..count].copy_from_slice(&chunk[start..start + count]);
        Ok(count)
    }

    /// Like [`read_at`](Self::read_at), writing into an uninitialized buffer
    /// without pre-zeroing it.
    ///
    /// # Errors
    ///
    /// As [`read_at`](Self::read_at).
    pub fn read_uninit(&self, offset: u64, buf: &mut [MaybeUninit<u8>]) -> io::Result<usize> {
        let Some((chunk, start, count)) = self.read_slice(offset, buf.len(), None)? else {
            return Ok(0);
        };
        buf[..count].write_copy_of_slice(&chunk[start..start + count]);
        Ok(count)
    }

    /// Fills `buf` from `offset`, across chunks, up to the end of the
    /// resource; the count read.
    ///
    /// # Errors
    ///
    /// As [`read_at`](Self::read_at).
    pub fn read_full(&self, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
        self.fill(offset, buf.len(), None, |start, bytes| {
            buf[start..start + bytes.len()].copy_from_slice(bytes);
        })
    }

    fn fill(
        &self,
        offset: u64,
        len: usize,
        generation: Option<u64>,
        mut copy: impl FnMut(usize, &[u8]),
    ) -> io::Result<usize> {
        let mut filled = 0;
        while filled < len {
            let Some(next) = offset.checked_add(filled as u64) else { break };
            let Some((chunk, start, count)) = self.read_slice(next, len - filled, generation)? else { break };
            copy(filled, &chunk[start..start + count]);
            filled += count;
        }
        Ok(filled)
    }

    /// Ends every read, now and later, with an error: the player closes.
    pub fn cancel(&self) {
        self.state.lock().cancelled = true;
        self.wake.notify_all();
    }

    fn read_slice(
        &self,
        offset: u64,
        max_len: usize,
        generation: Option<u64>,
    ) -> io::Result<Option<(Data, usize, usize)>> {
        {
            let state = self.state.lock();
            if state.interrupted(generation) {
                return Err(interrupted());
            }
            if max_len == 0 || state.size.is_some_and(|size| offset >= size) {
                return Ok(None);
            }
        }
        let index = offset / CHUNK_SIZE;
        let chunk = self.chunk(index, generation)?;
        let start = (offset - index * CHUNK_SIZE) as usize;
        let Some(available) = chunk.get(start..) else {
            return Ok(None);
        };
        let count = available.len().min(max_len);
        Ok((count > 0).then_some((chunk, start, count)))
    }

    /// Chunk `index`, from memory or storage, cut at the resource's end.
    fn chunk(&self, index: u64, generation: Option<u64>) -> io::Result<Data> {
        let method = {
            let mut state = self.state.lock();
            if state.interrupted(generation) {
                return Err(interrupted());
            }
            if let Some(data) = state.get_chunk(index) {
                return Ok(data);
            }
            state.version.as_ref().map(|version| version.method)
        };
        let offset = index.saturating_mul(CHUNK_SIZE);
        let mut selected = method.unwrap_or(LoadingMethod::NetworkOnly);
        let response = match self.fetch(offset, selected, generation) {
            Ok(response) => response,
            Err(error)
                if method.is_none()
                    && error.kind() == io::ErrorKind::ConnectionAborted
                    && self.file_source.supports_cache_only() =>
            {
                selected = LoadingMethod::CacheOnly;
                self.fetch(offset, selected, generation)?
            }
            Err(error) => return Err(error),
        };
        if selected == LoadingMethod::CacheOnly && !response.caching.is_usable(now()) {
            return Err(io::Error::other("the cached video range requires revalidation"));
        }
        let mut state = self.state.lock();
        if state.interrupted(generation) {
            return Err(interrupted());
        }
        let data = response.data().cloned().unwrap_or_default();
        let len = data.len() as u64;
        let total = response.total_size.or(state.size);
        let expected = total.map(|size| size.saturating_sub(offset).min(CHUNK_SIZE));
        let version = Version { method: selected, etag: response.etag, modified: response.modified };
        // Concurrent first reads also have to agree before either can add
        // to the cache. A past-end response may omit its validators.
        if len > CHUNK_SIZE
            || expected.is_some_and(|expected| len != expected)
            || state.size.is_some() && total != state.size
        {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "inconsistent video range length"));
        }
        if !data.is_empty() {
            if state.version.as_ref().is_some_and(|pinned| *pinned != version) {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "video changed during playback"));
            }
            state.version.get_or_insert(version);
        }
        state.size =
            total.or_else(|| (len < CHUNK_SIZE && (len > 0 || offset == 0)).then(|| offset.saturating_add(len)));
        state.put_chunk(index, &data);
        Ok(data)
    }

    /// One response for the chunk at `offset`.
    fn fetch(&self, offset: u64, method: LoadingMethod, generation: Option<u64>) -> io::Result<Response> {
        let mut resource = Resource::source(&self.url);
        resource.data_range = Some((offset, offset.saturating_add(CHUNK_SIZE - 1)));
        resource.loading_method = method;
        if method == LoadingMethod::NetworkOnly && !self.file_source.can_request(&resource) {
            return Err(io::Error::new(io::ErrorKind::ConnectionAborted, "no route to the video resource"));
        }
        let id = {
            let mut state = self.state.lock();
            if state.interrupted(generation) {
                return Err(interrupted());
            }
            let id = state.next_fetch;
            state.next_fetch += 1;
            state.in_flight.push((id, FetchState::Pending));
            id
        };
        let mut pending = Pending(Some((id, Arc::clone(&self.state), Arc::clone(&self.wake))));
        let (request, responder) = Request::once(move |response| pending.finish(FetchState::Ready(response)));
        self.file_source.load(&resource, responder);
        let outcome = {
            let mut state = self.state.lock();
            loop {
                if state.interrupted(generation) {
                    state.in_flight.retain(|(k, _)| *k != id);
                    return Err(interrupted());
                }
                if let Some(pos) =
                    state.in_flight.iter().position(|(k, slot)| *k == id && !matches!(slot, FetchState::Pending))
                {
                    break state.in_flight.swap_remove(pos).1;
                }
                self.wake.wait(&mut state);
            }
        };
        drop(request);
        let FetchState::Ready(response) = outcome else {
            return Err(io::Error::other("the video resource produced no response"));
        };
        if let Some(error) = response.error_ref() {
            if response.total_size.is_some_and(|total| offset >= total) {
                return Ok(response);
            }
            let (kind, message) = match error.reason {
                Reason::NotFound => (io::ErrorKind::NotFound, "the video resource was not found"),
                Reason::Connection => (io::ErrorKind::ConnectionAborted, "could not reach the video resource"),
                Reason::Server => (io::ErrorKind::Other, "the video server returned an error"),
                Reason::RateLimit => (io::ErrorKind::Other, "the video request was rate limited"),
                Reason::Other => (io::ErrorKind::Other, "could not load the video resource"),
            };
            return Err(io::Error::new(kind, message));
        }
        Ok(response)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;

    use super::*;
    use crate::storage::{ResourceError, Responder, ResponseBody};

    enum Mode {
        Known,
        CachedWithNetwork(Vec<u8>),
        CacheOnly,
    }

    /// Serves `bytes` with `total_size` under `Mode::Known`, or serves `bytes`
    /// from cache without a size and handles `NetworkOnly` requests per `mode`.
    struct Bytes {
        bytes: Vec<u8>,
        mode: Mode,
    }

    impl FileSource for Bytes {
        fn load(&self, resource: &Resource, responder: Responder) {
            let (first, last) = resource.data_range.unwrap();
            let net = resource.loading_method == LoadingMethod::NetworkOnly;
            let known_size = matches!(self.mode, Mode::Known) || net;
            let source = match (&self.mode, net) {
                (Mode::CachedWithNetwork(fresh), true) => fresh.as_slice(),
                (Mode::CacheOnly, true) => {
                    responder.send(Response::error(ResourceError::new(Reason::Other, "unsupported request")));
                    return;
                }
                _ => self.bytes.as_slice(),
            };
            let total = source.len() as u64;
            let response = if first >= total {
                let base = if known_size {
                    Response::error(ResourceError::new(Reason::Other, "range not satisfiable"))
                } else {
                    Response::ok(Arc::new(Vec::new()))
                };
                Response { total_size: known_size.then_some(total), ..base }
            } else {
                let data: Vec<u8> =
                    source.iter().copied().skip(first as usize).take((last - first + 1) as usize).collect();
                Response {
                    body: ResponseBody::Data(Arc::new(data)),
                    total_size: known_size.then_some(total),
                    ..Response::default()
                }
            };
            std::thread::spawn(move || responder.send(response));
        }

        fn can_request(&self, resource: &Resource) -> bool {
            !matches!(self.mode, Mode::CacheOnly) || resource.loading_method.allows_cache()
        }

        fn supports_cache_only(&self) -> bool {
            true
        }
    }

    fn bytes(length: usize) -> Vec<u8> {
        (0..length).map(|i| (i % 251) as u8).collect()
    }

    #[test]
    fn reads_cross_chunks_and_stop_at_the_end() {
        let content = bytes(CHUNK_SIZE as usize * 2 + 100);
        let source = ByteSource::new(Arc::new(Bytes { bytes: content.clone(), mode: Mode::Known }), "file://video");
        assert_eq!(Some(content.len() as u64), source.size().unwrap());
        let mut buf = vec![0; 300];
        let offset = CHUNK_SIZE - 50;
        assert_eq!(300, source.read_full(offset, &mut buf).unwrap());
        assert_eq!(&content[offset as usize..offset as usize + 300], &buf[..]);
        let mut uninit = [MaybeUninit::uninit(); 16];
        assert_eq!(16, source.read_uninit(10, &mut uninit).unwrap());
        #[expect(unsafe_code, reason = "reading back bytes initialized by read_uninit")]
        let initialized = uninit.map(|b| unsafe { b.assume_init() });
        assert_eq!(&content[10..26], &initialized);
        let end = content.len() as u64;
        assert_eq!(40, source.read_full(end - 40, &mut buf).unwrap());
        assert_eq!(0, source.read_at(end, &mut buf).unwrap());

        let aligned = bytes(CHUNK_SIZE as usize);
        let boundary = ByteSource::new(Arc::new(Bytes { bytes: aligned, mode: Mode::Known }), "https://video");
        assert_eq!(0, boundary.read_at(CHUNK_SIZE, &mut buf).unwrap());
    }

    #[test]
    fn the_first_read_uses_one_version_even_without_a_size_query() {
        let cached = vec![1u8; CHUNK_SIZE as usize + 100];
        let fresh = vec![2u8; CHUNK_SIZE as usize + 250];
        let source = ByteSource::new(
            Arc::new(Bytes { bytes: cached, mode: Mode::CachedWithNetwork(fresh.clone()) }),
            "https://video",
        );
        let mut buf = [0u8; 4];
        assert_eq!(4, source.read_full(CHUNK_SIZE - 2, &mut buf).unwrap());
        assert_eq!([2, 2, 2, 2], buf);
        assert_eq!(Some(fresh.len() as u64), source.size().unwrap());
    }

    #[test]
    fn a_changed_etag_rejects_the_next_range_even_at_the_same_size() {
        struct Replaced;
        impl FileSource for Replaced {
            fn load(&self, resource: &Resource, responder: Responder) {
                let (start, _) = resource.data_range.unwrap();
                responder.send(Response {
                    etag: Some(if start == 0 { "old" } else { "new" }.into()),
                    total_size: Some(2 * CHUNK_SIZE),
                    ..Response::ok(Arc::new(vec![0; CHUNK_SIZE as usize]))
                });
            }
            fn can_request(&self, _: &Resource) -> bool {
                true
            }
        }
        let source = ByteSource::new(Arc::new(Replaced), "https://video");
        let error = source.read_full(CHUNK_SIZE - 1, &mut [0; 2]).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn a_missing_offline_chunk_cannot_be_filled_from_a_newer_video() {
        struct Prefix;
        impl FileSource for Prefix {
            fn load(&self, resource: &Resource, responder: Responder) {
                let (start, _) = resource.data_range.unwrap();
                let response = match (start, resource.loading_method) {
                    (0, LoadingMethod::NetworkOnly) => {
                        Response::error(ResourceError::new(Reason::Connection, "offline"))
                    }
                    (0, _) => Response::ok(Arc::new(vec![1; CHUNK_SIZE as usize])),
                    (_, LoadingMethod::CacheOnly) => Response::not_found("missing chunk"),
                    _ => Response::ok(Arc::new(vec![2; CHUNK_SIZE as usize])),
                };
                responder.send(response);
            }
            fn can_request(&self, _: &Resource) -> bool {
                true
            }
            fn supports_cache_only(&self) -> bool {
                true
            }
        }
        let source = ByteSource::new(Arc::new(Prefix), "https://video");
        assert_eq!(None, source.size().unwrap());
        let error = source.read_full(CHUNK_SIZE - 1, &mut [0; 2]).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::NotFound);
    }

    #[test]
    fn resolve_size_reads_to_the_end_of_a_cache_only_source_without_a_length() {
        let cached = bytes(CHUNK_SIZE as usize + 123);
        let source = ByteSource::new(Arc::new(Bytes { bytes: cached.clone(), mode: Mode::CacheOnly }), "https://v");
        assert_eq!(None, source.size().unwrap());
        assert_eq!(None, source.resolve_size(|| true).unwrap());
        assert_eq!(Some(cached.len() as u64), source.resolve_size(|| false).unwrap());
        assert_eq!(Some(cached.len() as u64), source.size().unwrap());
    }

    #[test]
    fn cancelling_pending_reads_interrupts_the_queue_and_keeps_the_pinned_version() {
        struct File(mpsc::Sender<Responder>);
        impl FileSource for File {
            fn load(&self, _: &Resource, responder: Responder) {
                self.0.send(responder).unwrap();
            }
            fn can_request(&self, _: &Resource) -> bool {
                true
            }
        }
        let (tx, rx) = mpsc::channel();
        let source = Arc::new(ByteSource::new(Arc::new(File(tx)), "https://video"));
        let start = |offset| {
            let read = source.begin_read();
            std::thread::spawn(move || read.read_full_uninit(offset, &mut [MaybeUninit::uninit(); 1]))
        };
        let chunk =
            |tag: &str| Response { etag: Some(tag.into()), ..Response::ok(Arc::new(vec![1; CHUNK_SIZE as usize])) };
        let first = start(0);
        rx.recv().unwrap().send(chunk("v1"));
        assert_eq!(first.join().unwrap().unwrap(), 1);
        let active = start(CHUNK_SIZE);
        let pending = rx.recv().unwrap();
        let queued = source.begin_read();
        source.cancel_pending();
        assert_eq!(active.join().unwrap().unwrap_err().kind(), io::ErrorKind::Interrupted);
        assert!(pending.is_cancelled());
        assert_eq!(
            queued.read_full_uninit(0, &mut [MaybeUninit::uninit(); 1]).unwrap_err().kind(),
            io::ErrorKind::Interrupted
        );
        assert_eq!(start(0).join().unwrap().unwrap(), 1);
        let next = start(CHUNK_SIZE);
        rx.recv().unwrap().send(chunk("v2"));
        assert_eq!(next.join().unwrap().unwrap_err().kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn a_cancelled_source_stops_reading() {
        struct Never(mpsc::SyncSender<Responder>);
        impl FileSource for Never {
            fn load(&self, _resource: &Resource, responder: Responder) {
                self.0.try_send(responder).unwrap();
            }
            fn can_request(&self, _resource: &Resource) -> bool {
                true
            }
        }
        let (loading, loads) = mpsc::sync_channel(1);
        let source = Arc::new(ByteSource::new(Arc::new(Never(loading)), "https://video"));
        let reader = Arc::clone(&source);
        let read = std::thread::spawn(move || reader.read_at(0, &mut [0; 4]));
        let pending = loads.recv().unwrap();
        source.cancel();
        assert_eq!(io::ErrorKind::Interrupted, read.join().unwrap().unwrap_err().kind());
        assert!(pending.is_cancelled());
    }

    #[cfg(has_ambient_cache)]
    #[test]
    fn an_abandoned_cached_loader_read_returns_an_error() {
        use crate::exec::pool::Pool;
        use crate::storage::Loader;
        use crate::storage::file_source::Cache;

        struct MissCache;
        impl FileSource for MissCache {
            fn load(&self, _resource: &Resource, responder: Responder) {
                responder.send(Response::not_found("miss"));
            }
            fn can_request(&self, _resource: &Resource) -> bool {
                true
            }
        }
        impl Cache for MissCache {
            fn put(&self, _resource: &Resource, _response: &Response) {}
        }

        struct DropNetwork;
        impl FileSource for DropNetwork {
            fn load(&self, _resource: &Resource, responder: Responder) {
                drop(responder);
            }
            fn can_request(&self, _resource: &Resource) -> bool {
                true
            }
        }

        let pool = Pool::new(1);
        let loader = Loader::builder(&pool).database(Arc::new(MissCache)).network(Arc::new(DropNetwork)).build();
        let source = ByteSource::new(Arc::new(loader), "https://example.test/video.mp4");
        assert_eq!(io::ErrorKind::Other, source.read_at(0, &mut [0; 4]).unwrap_err().kind());
    }
}
