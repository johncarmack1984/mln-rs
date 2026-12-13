//! Callback-driven tile sources.

use std::any::Any;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};

use mln_style::crs::WorldMapping;
use mln_style::error::Error;
use mln_style::geo::LatLngBounds;
use mln_style::hash::HashMap;
use mln_style::layer::SourceKind;
use mln_style::range::Range;
use mln_style::source::SourceTypeInfo;
use mln_style::source::dynamic::{DynamicSourceData, DynamicSourceParser, DynamicStyleSourceType};
use mln_style::tile_id::CanonicalTileID;
use mln_style::tileset::{RasterEncoding, Scheme};
use mln_style::{Edit, Source, Style, constants};
use parking_lot::Mutex;

use super::dynamic::{
    DynamicLoadContext, DynamicOrigin, DynamicOriginUpdate, DynamicSourceHandler, DynamicSourceType, DynamicTileItem,
    DynamicWorldCopy,
};
use super::{Cover, Replier, TileNecessity, TileTimes};
use crate::exec::pool::TaskGroup;
use crate::storage::Data;
use crate::tile::TileData;
use crate::tile::tile_range::TileRange;
use crate::{Map, RegistryBuilder};

const MAX_TILE_SIZE: u32 = constants::EXTENT as u32;

/// Grid and metadata shared by a source's renderers.
#[derive(Clone, Debug, PartialEq)]
pub struct TileSourceOptions {
    /// Tile width and height in pixels, a power of two from 1 through 8192.
    pub tile_size: u16,
    /// Inclusive zoom limits, within 0 through 32.
    pub zoom_range: Range<u8>,
    /// Row numbering for both requests and invalidation.
    pub scheme: Scheme,
    pub bounds: Option<LatLngBounds>,
    pub attribution: Option<String>,
    pub dem_encoding: RasterEncoding,
    /// Also fetch prefetch and fallback tiles.
    pub fetches_optional: bool,
}

impl TileSourceOptions {
    /// Checks a tile width before narrowing it to the grid's storage type.
    pub fn tile_size(size: u32) -> Result<u16, Error> {
        if !size.is_power_of_two() || size > MAX_TILE_SIZE {
            return Err(Error::invalid_argument(format!(
                "tile_size must be a power of two within [1, {MAX_TILE_SIZE}]"
            )));
        }
        Ok(size as u16)
    }

    pub fn validate(&self) -> Result<(), Error> {
        Self::tile_size(u32::from(self.tile_size))?;
        if self.zoom_range.min > self.zoom_range.max {
            return Err(Error::invalid_argument("min_zoom must be less than or equal to max_zoom"));
        }
        if self.zoom_range.max > 32 {
            return Err(Error::invalid_argument("max_zoom must be an integer within [0, 32]"));
        }
        Ok(())
    }
}

impl Default for TileSourceOptions {
    fn default() -> Self {
        Self {
            tile_size: constants::TILE_SIZE_I,
            zoom_range: Range::new(0, constants::DEFAULT_MAX_ZOOM),
            scheme: Scheme::Xyz,
            bounds: None,
            attribution: None,
            dem_encoding: RasterEncoding::Mapbox,
            fetches_optional: false,
        }
    }
}

/// A registered type of callback-driven tile source.
#[derive(Clone, Copy, Debug)]
pub struct TileSourceType(&'static DynamicSourceType);

impl TileSourceType {
    /// Registers a process-lifetime type feeding geometry, raster or raster-DEM
    /// layers. Only the name and kind live for the process's lifetime.
    pub fn register(builder: &mut RegistryBuilder, name: &str, kind: SourceKind) -> Result<Self, Error> {
        Self::register_type(builder, name, kind, None)
    }

    /// Registers a type that a style can instantiate. The factory receives
    /// each source's ID and its full JSON object once, at parse time.
    /// Reloading an unchanged source keeps its provider and cached tiles.
    /// The registry keeps the type descriptor for the life of the process,
    /// so capture per-registry resources weakly in the factory.
    pub fn register_json<P: Fn(TileRequest) + Send + Sync + 'static>(
        builder: &mut RegistryBuilder,
        name: &str,
        kind: SourceKind,
        create: impl Fn(&str, &str) -> Result<(TileSourceOptions, P), String> + Send + Sync + 'static,
    ) -> Result<Self, Error> {
        let parser: DynamicSourceParser = Arc::new(move |id, json| {
            let (options, provider) = create(id, json)?;
            let instance = Instance::new(options, provider).map_err(|e| e.message)?;
            Ok(Arc::new(instance))
        });
        Self::register_type(builder, name, kind, Some(parser))
    }

    fn register_type(
        builder: &mut RegistryBuilder,
        name: &str,
        kind: SourceKind,
        parser: Option<DynamicSourceParser>,
    ) -> Result<Self, Error> {
        if name.is_empty() {
            return Err(Error::invalid_argument("source type name cannot be empty"));
        }
        if builder.has_source_type(name) {
            return Err(Error::already_exists(format!("source type '{name}' is already registered")));
        }
        if matches!(kind, SourceKind::None | SourceKind::Any) {
            return Err(Error::invalid_argument("a tile source must feed layers of one source kind"));
        }
        let name = Box::leak(name.to_owned().into_boxed_str());
        let style = DynamicStyleSourceType::leak(
            SourceTypeInfo { name, layer_kind: kind, from_json: parser.is_some() },
            parser,
        )
        .map_err(|e| Error::invalid_argument(e.to_string()))?;
        let ty = DynamicSourceType::leak(style, Arc::new(Handler(kind)))
            .map_err(|e| Error::invalid_argument(e.to_string()))?;
        builder.add_dynamic_source_type(ty).map_err(|e| Error::already_exists(e.to_string()))?;
        Ok(Self(ty))
    }

    /// Creates a source for [`Map::add_source`] and a handle to refresh its tiles.
    /// The provider runs on the render thread. Answer inline or hand the
    /// request to a worker without blocking. World copies and overscaled
    /// tiles share a fetch for their canonical tile within a renderer.
    pub fn source(
        self,
        id: &str,
        options: TileSourceOptions,
        provider: impl Fn(TileRequest) + Send + Sync + 'static,
    ) -> Result<(Source, TileInvalidator), Error> {
        let instance = Instance::new(options, provider)?;
        let invalidator = instance.invalidator.clone();
        let source = self.0.style_type().create_source(id, "{}").with_description(Some(Arc::new(instance)));
        Ok((source, invalidator))
    }
}

/// The tiles to fetch again, in the source's scheme or in geographic coordinates.
#[derive(Clone, Copy, Debug)]
pub enum TileSelection {
    /// Clear live and cached tiles, including their last rendered data.
    All,
    Tile(CanonicalTileID),
    Region(LatLngBounds),
}

impl Map {
    // Keep the invalidator live across a restyle, including commands issued
    // before any renderer sees the new style.
    pub(crate) fn retain_tile_sources(&self, style: &mut Arc<Style>) {
        for old in self.sources() {
            let Some(previous) = DynamicSourceData::recover(old) else { continue };
            let Some(source) = style.source(old.id()) else { continue };
            let Some(next) = DynamicSourceData::recover(source) else { continue };
            if std::ptr::eq(previous.dynamic_type(), next.dynamic_type())
                && previous.options_json() == next.options_json()
                && let (Some(a), Some(b)) = (instance(old), instance(source))
                && a.options == b.options
            {
                let edit = Edit::SetSourceDescription {
                    id: old.id().to_owned(),
                    instance: source.instance(),
                    load: source.data().load(),
                    description: old.data().description().cloned(),
                };
                let _ = Arc::make_mut(style).apply(edit);
            }
        }
    }

    /// Invalidates selected tiles in every renderer drawing this source.
    pub fn invalidate_source_tiles(&self, id: &str, selection: TileSelection) -> Result<(), Error> {
        let source = self.source(id).ok_or_else(|| Error::not_found(format!("source \"{id}\" does not exist")))?;
        let instance = instance(source)
            .ok_or_else(|| Error::invalid_argument(format!("source \"{id}\" does not support tile invalidation")))?;
        match selection {
            TileSelection::All => instance.invalidator.clear(),
            TileSelection::Tile(id) => instance.invalidator.invalidate(id),
            TileSelection::Region(bounds) => instance.invalidator.invalidate_region(bounds),
        }
        Ok(())
    }
}

/// A successful answer to a [`TileRequest`].
#[derive(Clone)]
#[non_exhaustive]
pub enum TileReply {
    /// A vector tile or GeoJSON features in tile coordinates.
    Geometry(TileData),
    /// An encoded raster image.
    Raster(Data),
    /// An encoded elevation image.
    Dem(Data),
    /// A tile with nothing to draw.
    Empty,
    /// A tile the source lacks. A parent may stand in.
    Missing,
}

#[derive(Clone)]
struct Answer {
    result: Result<TileReply, Error>,
    times: TileTimes,
    retrying: bool,
}
type Cancel = Box<dyn FnOnce() + Send>;
type Subscriber = Replier<Box<dyn Any + Send>>;
// Release the lock before calling or dropping callbacks: a captured TileRequest locks it on drop.
struct Tiles {
    entries: Mutex<HashMap<CanonicalTileID, Entry>>,
    world: WorldMapping,
    scheme: Scheme,
    tasks: TaskGroup,
    clear: AtomicBool,
}

fn in_scheme(mut id: CanonicalTileID, scheme: Scheme) -> CanonicalTileID {
    if scheme == Scheme::Tms {
        id.y = ((1u64 << id.z) - 1) as u32 - id.y;
    }
    id
}

struct Entry {
    // The first copy's load identifies the fetch even after that copy leaves.
    fetch: u64,
    copies: Vec<Subscriber>,
    cancel: Option<Cancel>,
    answer: Option<Answer>,
    release: Option<Cancel>,
}

/// A single fetch. Call [`respond`](Self::respond) once, from any thread.
/// Dropping an unanswered request fails the tile unless it was cancelled.
pub struct TileRequest {
    id: CanonicalTileID,
    world: WorldMapping,
    canonical: CanonicalTileID,
    necessity: TileNecessity,
    load: u64,
    tiles: Weak<Tiles>,
}

impl TileRequest {
    /// The tile in the source's scheme.
    #[must_use]
    pub fn id(&self) -> CanonicalTileID {
        self.id
    }

    /// The north-origin tile, for cutting geometry and computing bounds.
    #[must_use]
    pub fn canonical(&self) -> CanonicalTileID {
        self.canonical
    }

    /// Whether the renderer requires the tile or is prefetching it.
    #[must_use]
    pub fn necessity(&self) -> TileNecessity {
        self.necessity
    }

    /// The projection in which to cut geographic features.
    #[must_use]
    pub fn world(&self) -> &WorldMapping {
        &self.world
    }

    /// Whether the engine has stopped waiting for this fetch.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.tiles
            .upgrade()
            .is_none_or(|tiles| tiles.entries.lock().get(&self.id).is_none_or(|entry| entry.fetch != self.load))
    }

    /// Installs a cancellation callback, replacing any previous one.
    /// Runs on the cancelling thread, or immediately if already cancelled.
    pub fn on_cancel(&self, callback: impl FnOnce() + Send + 'static) {
        if let Some(tiles) = self.tiles.upgrade() {
            let mut entries = tiles.entries.lock();
            if let Some(entry) = entries.get_mut(&self.id)
                && entry.fetch == self.load
            {
                let old = entry.cancel.replace(Box::new(callback));
                drop(entries);
                drop(old);
                return;
            }
        }
        callback();
    }

    /// Runs a provider's work in request order off the render thread.
    /// When the renderer lets go of the tile, even after a successful
    /// answer, the same lane runs `release` after `fetch`.
    #[doc(hidden)]
    pub fn dispatch(self, fetch: impl FnOnce(Self) + Send + 'static, release: impl FnOnce() + Send + 'static) {
        let Some(tiles) = self.tiles.upgrade() else { return };
        let tasks = tiles.tasks.clone();
        let id = self.id;
        let load = self.load;
        if self.is_cancelled() {
            return;
        }
        tasks.spawn(move || fetch(self));
        let notify = move || tasks.spawn(release);
        let mut entries = tiles.entries.lock();
        if let Some(entry) = entries.get_mut(&id)
            && entry.fetch == load
        {
            let old = entry.release.replace(Box::new(notify));
            drop(entries);
            drop(old);
        } else {
            drop(entries);
            notify();
        }
    }

    /// Answers this fetch. A late answer after cancellation has no effect.
    pub fn respond(mut self, answer: Result<TileReply, Error>) {
        self.finish(Answer { result: answer, times: TileTimes::default(), retrying: false });
    }

    /// Delivers a tile with its cache timestamps.
    pub fn deliver(mut self, reply: TileReply, times: TileTimes) {
        self.finish(Answer { result: Ok(reply), times, retrying: false });
    }

    /// Reports a failure eligible for retry when connectivity returns.
    pub fn fail_retrying(mut self, error: Error) {
        self.finish(Answer { result: Err(error), times: TileTimes::default(), retrying: true });
    }

    /// Computes a tile on the worker pool if the fetch is still live.
    pub fn build(self, times: TileTimes, make: impl FnOnce(&Self) -> TileReply + Send + 'static) {
        if let Some(tiles) = self.tiles.upgrade() {
            tiles.tasks.pool().spawn(move || {
                if !self.is_cancelled() {
                    let reply = make(&self);
                    self.deliver(reply, times);
                }
            });
        }
    }

    fn finish(&mut self, answer: Answer) {
        let Some(tiles) = std::mem::take(&mut self.tiles).upgrade() else { return };
        let mut entries = tiles.entries.lock();
        let Some(entry) = entries.get_mut(&self.id) else { return };
        if entry.fetch != self.load {
            return;
        }
        let cancel = entry.cancel.take();
        entry.answer = Some(answer);
        let copies = entry.copies.clone();
        drop(entries);
        drop(cancel);
        for copy in copies {
            copy.send(Box::new(()));
        }
    }
}

impl Drop for TileRequest {
    fn drop(&mut self) {
        if self.tiles.strong_count() != 0 {
            self.finish(Answer {
                result: Err(Error::failed("tile request dropped without a reply")),
                times: TileTimes::default(),
                retrying: false,
            });
        }
    }
}

/// Refreshes one source in every renderer drawing it, without keeping it alive.
/// Invalidation cancels pending fetches and wakes the renderer. Tiles fetch
/// again when required, including those returning from the cache.
#[derive(Clone, Default)]
pub struct TileInvalidator(Arc<Mutex<Vec<Weak<Tiles>>>>);

impl TileInvalidator {
    /// Invalidates all copies of `id`, in the same scheme as [`TileRequest::id`].
    pub fn invalidate(&self, id: CanonicalTileID) {
        self.remove(|_, entries| entries.remove(&id).into_iter().collect());
    }

    /// Refreshes all tiles, retaining their last data until a successful reply.
    pub fn invalidate_all(&self) {
        self.remove(|_, entries| entries.drain().map(|(_, entry)| entry).collect());
    }

    /// Discards even the last rendered data at the next cover update.
    pub fn clear(&self) {
        self.remove(|tiles, entries| {
            tiles.clear.store(true, Ordering::Release);
            entries.drain().map(|(_, entry)| entry).collect()
        });
    }

    /// Invalidates tiles intersecting the region in each renderer's projection.
    pub fn invalidate_region(&self, bounds: LatLngBounds) {
        self.remove(|tiles, entries| {
            let world = &tiles.world;
            let projected = (!world.is_mercator()).then(|| world.lng_lat_box_to_world_box(&bounds));
            let mut ranges = HashMap::default();
            entries
                .extract_if(|id, _| {
                    let range = ranges.entry(id.z).or_insert_with(|| match &projected {
                        None => TileRange::from_lat_lng_bounds(&bounds, id.z),
                        Some(area) => TileRange::from_world_box_for(world, area, id.z, id.z),
                    });
                    range.contains(&in_scheme(*id, tiles.scheme))
                })
                .map(|(_, entry)| entry)
                .collect()
        });
    }

    fn remove(&self, remove: impl Fn(&Tiles, &mut HashMap<CanonicalTileID, Entry>) -> Vec<Entry>) {
        let renderers: Vec<_> = self.0.lock().iter().filter_map(Weak::upgrade).collect();
        for tiles in renderers {
            let removed = remove(&tiles, &mut tiles.entries.lock());
            for mut entry in removed {
                entry.cancel();
                entry.wake_copies();
            }
        }
    }
}

impl Entry {
    fn wake_copies(self) {
        for copy in self.copies {
            copy.send(Box::new(()));
        }
    }

    fn cancel(&mut self) {
        if let Some(cancel) = self.cancel.take() {
            cancel();
        }
        if let Some(release) = self.release.take() {
            release();
        }
    }
}

struct Instance {
    options: TileSourceOptions,
    provider: Box<dyn Fn(TileRequest) + Send + Sync>,
    invalidator: TileInvalidator,
}

impl Instance {
    fn new(options: TileSourceOptions, provider: impl Fn(TileRequest) + Send + Sync + 'static) -> Result<Self, Error> {
        options.validate()?;
        Ok(Self { options, provider: Box::new(provider), invalidator: TileInvalidator::default() })
    }
}

fn instance(source: &Source) -> Option<&Instance> {
    source.data().description()?.downcast_ref()
}

struct Handler(SourceKind);

impl DynamicSourceHandler for Handler {
    fn supply(&self, source: &Source) -> Box<dyn DynamicOrigin> {
        Box::new(Origin { kind: self.0, source: source.clone(), tiles: None })
    }

    fn attribution(&self, source: &Source) -> Option<String> {
        instance(source)?.options.attribution.clone()
    }
}

struct Origin {
    kind: SourceKind,
    source: Source,
    tiles: Option<Arc<Tiles>>,
}

struct Subscription {
    id: CanonicalTileID,
    fetch: u64,
    load: u64,
    tiles: Arc<Tiles>,
}

impl Drop for Subscription {
    fn drop(&mut self) {
        let mut entries = self.tiles.entries.lock();
        let Some(entry) = entries.get_mut(&self.id) else { return };
        if entry.fetch != self.fetch {
            return;
        }
        entry.copies.retain(|copy| copy.load != self.load);
        if entry.copies.is_empty() {
            let removed = entries.remove(&self.id);
            drop(entries);
            if let Some(mut entry) = removed {
                entry.cancel();
            }
        }
    }
}

impl DynamicOrigin for Origin {
    fn kind(&self) -> SourceKind {
        self.kind
    }

    fn update(&mut self, update: &mut DynamicOriginUpdate<'_>) -> Option<Cover> {
        let source = update.source();
        let previous = instance(&self.source);
        let instance = instance(source)?;
        let world = &update.map().world;
        if previous.is_none_or(|old| !std::ptr::eq(old, instance))
            || self.tiles.as_ref().is_none_or(|tiles| &tiles.world != world)
        {
            self.source = source.clone();
            let world = world.clone();
            update.clear_tiles();
            let tiles = Arc::new(Tiles {
                world,
                scheme: instance.options.scheme,
                entries: Mutex::default(),
                tasks: TaskGroup::serial(update.pool()),
                clear: AtomicBool::new(false),
            });
            let mut renderers = instance.invalidator.0.lock();
            renderers.retain(|renderer| renderer.strong_count() > 0);
            renderers.push(Arc::downgrade(&tiles));
            self.tiles = Some(tiles);
        } else if self.tiles.as_ref().is_some_and(|tiles| tiles.clear.swap(false, Ordering::Acquire)) {
            update.clear_tiles();
        }
        let options = &instance.options;
        if self.kind == SourceKind::RasterDem {
            update.set_encoding(options.dem_encoding);
        }
        Some(Cover {
            tile_size: options.tile_size,
            zoom_range: options.zoom_range,
            bounds: options.bounds,
            round_zoom: self.kind != SourceKind::Geometry,
            overscale: self.kind == SourceKind::Geometry,
            prefetch: true,
            synchronous: false,
        })
    }

    fn start(&mut self, _: &mut DynamicLoadContext<'_, '_>, _: Option<DynamicWorldCopy<'_>>) -> Box<dyn Any> {
        Box::new(None::<Subscription>)
    }

    fn set_necessity(&mut self, tile: &mut dyn Any, _: TileNecessity, cx: &mut DynamicLoadContext<'_, '_>) {
        let Some(subscription) = tile.downcast_mut::<Option<Subscription>>() else { return };
        let (Some(instance), Some(tiles)) = (instance(&self.source), &self.tiles) else { return };
        if cx.necessity() == TileNecessity::Optional && !instance.options.fetches_optional {
            if let Some(sub) = subscription.as_ref()
                && tiles.entries.lock().get(&sub.id).is_some_and(|entry| entry.answer.is_none())
            {
                *subscription = None;
                cx.keep_data();
            }
            return;
        }
        if subscription.is_some() {
            return;
        }
        let canonical = cx.id().canonical;
        let id = in_scheme(canonical, tiles.scheme);
        cx.reload();
        let copy = cx.begin_load();
        let load = copy.load;
        let mut entries = tiles.entries.lock();
        let entry = entries.entry(id).or_insert_with(|| Entry {
            fetch: load,
            copies: Vec::new(),
            cancel: None,
            answer: None,
            release: None,
        });
        *subscription = Some(Subscription { id, fetch: entry.fetch, load, tiles: Arc::clone(tiles) });
        entry.copies.push(copy.clone());
        if entry.answer.is_some() {
            drop(entries);
            copy.send(Box::new(()));
        } else if entry.fetch == load {
            drop(entries);
            (instance.provider)(TileRequest {
                id,
                canonical,
                necessity: cx.necessity(),
                world: tiles.world.clone(),
                load,
                tiles: Arc::downgrade(tiles),
            });
        }
    }

    fn retry(&mut self, tile: &mut dyn Any, cx: &mut DynamicLoadContext<'_, '_>) {
        let Some(subscription) = tile.downcast_mut::<Option<Subscription>>() else { return };
        let Some(sub) = subscription.as_ref() else { return };
        let mut entries = sub.tiles.entries.lock();
        let Some(entry) = entries.get(&sub.id) else { return };
        // The first copy retires the failed answer. The others join its
        // replacement, even if the provider answered inline.
        let failed = if entry.fetch == sub.fetch {
            if !entry.answer.as_ref().is_some_and(|answer| answer.retrying) {
                return;
            }
            entries.remove(&sub.id)
        } else {
            None
        };
        drop(entries);
        if let Some(entry) = failed {
            entry.wake_copies();
        }
        *subscription = None;
        self.set_necessity(tile, cx.necessity(), cx);
    }

    fn receive(&mut self, tile: &mut dyn Any, _: Box<dyn Any + Send>, cx: &mut DynamicLoadContext<'_, '_>) {
        let Some(subscription) = tile.downcast_mut::<Option<Subscription>>() else { return };
        let Some(sub) = subscription.as_ref() else { return };
        // Look up the answer at consumption time. An invalidation can overtake
        // a queued reply, even when a replacement fetch already answered.
        let answer = sub
            .tiles
            .entries
            .lock()
            .get(&sub.id)
            .filter(|entry| entry.fetch == sub.fetch)
            .and_then(|entry| entry.answer.clone());
        let Some(answer) = answer else {
            *subscription = None;
            cx.changed();
            return;
        };
        cx.set_times(answer.times);
        match answer.result {
            Ok(TileReply::Geometry(data)) => cx.deliver(Some(DynamicTileItem::Geometry(data))),
            Ok(TileReply::Raster(data)) => cx.deliver(Some(DynamicTileItem::Raster(data))),
            Ok(TileReply::Dem(data)) => cx.deliver(Some(DynamicTileItem::Dem(data))),
            Ok(TileReply::Empty) => cx.deliver(None),
            Ok(TileReply::Missing) => cx.missing(),
            Err(error) if answer.retrying => cx.fail_retrying(error),
            Err(error) => cx.fail(error),
        }
    }
}
