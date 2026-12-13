//! Callback-driven tile sources.

use std::any::Any;
use std::sync::{Arc, Weak};

use mln_style::crs::WorldMapping;
use mln_style::error::Error;
use mln_style::geo::LatLngBounds;
use mln_style::hash::HashMap;
use mln_style::layer::SourceKind;
use mln_style::range::Range;
use mln_style::source::SourceTypeInfo;
use mln_style::source::dynamic::DynamicStyleSourceType;
use mln_style::tile_id::CanonicalTileID;
use mln_style::tileset::{RasterEncoding, Scheme};
use mln_style::{Source, constants};
use parking_lot::Mutex;

use super::dynamic::{
    DynamicLoadContext, DynamicOrigin, DynamicOriginUpdate, DynamicSourceHandler, DynamicSourceType, DynamicTileItem,
    DynamicWorldCopy,
};
use super::{Cover, Replier, TileNecessity};
use crate::storage::Data;
use crate::tile::TileData;
use crate::{Map, RegistryBuilder};

const MAX_TILE_SIZE: u16 = 8192;

/// Supplies tiles for one source. A closure taking a [`TileRequest`] works too.
///
/// [`fetch`](Self::fetch) runs on the render thread. Answer inline or hand the
/// request to a worker without blocking. World copies and overscaled tiles
/// share a fetch for their canonical tile within a renderer.
pub trait SimpleTileSource: Send + Sync + 'static {
    fn fetch(&self, request: TileRequest);
}

impl<F: Fn(TileRequest) + Send + Sync + 'static> SimpleTileSource for F {
    fn fetch(&self, request: TileRequest) {
        self(request);
    }
}

/// The grid and metadata of a [`SimpleTileSource`].
#[derive(Clone, Debug)]
pub struct SimpleTileOptions {
    /// Tile width and height in pixels, a power of two from 1 through 8192.
    pub tile_size: u16,
    /// Inclusive zoom limits, within 0 through 32.
    pub zoom_range: Range<u8>,
    /// Row numbering for both requests and invalidation.
    pub scheme: Scheme,
    pub bounds: Option<LatLngBounds>,
    pub attribution: Option<String>,
    pub dem_encoding: RasterEncoding,
}

impl Default for SimpleTileOptions {
    fn default() -> Self {
        Self {
            tile_size: constants::TILE_SIZE_I,
            zoom_range: Range::new(0, constants::DEFAULT_MAX_ZOOM),
            scheme: Scheme::Xyz,
            bounds: None,
            attribution: None,
            dem_encoding: RasterEncoding::Mapbox,
        }
    }
}

/// A programmatic source type. Register once per type, then add any number
/// of sources with [`Map::add_simple_tile_source`].
#[derive(Clone, Copy, Debug)]
pub struct SimpleTileSourceType(&'static DynamicSourceType);

impl SimpleTileSourceType {
    /// Registers a process-lifetime type feeding geometry, raster or raster-DEM
    /// layers. Only the name and kind live for the process's lifetime.
    pub fn register(builder: &mut RegistryBuilder, name: &'static str, kind: SourceKind) -> Result<Self, Error> {
        if builder.has_source_type(name) {
            return Err(Error::already_exists(format!("source type '{name}' is already registered")));
        }
        if matches!(kind, SourceKind::None | SourceKind::Any) {
            return Err(Error::invalid_argument("a tile source must feed layers of one source kind"));
        }
        let style = DynamicStyleSourceType::leak(SourceTypeInfo { name, layer_kind: kind, from_json: false }, None)
            .map_err(|e| Error::invalid_argument(e.to_string()))?;
        let ty = DynamicSourceType::leak(style, Arc::new(Handler(kind)))
            .map_err(|e| Error::invalid_argument(e.to_string()))?;
        builder.add_dynamic_source_type(ty).map_err(|e| Error::already_exists(e.to_string()))?;
        Ok(Self(ty))
    }

    /// Creates a source for [`Map::add_source`] and a handle to refresh its tiles.
    pub fn source(
        self,
        id: &str,
        options: SimpleTileOptions,
        provider: impl SimpleTileSource,
    ) -> Result<(Source, TileInvalidator), Error> {
        if !options.tile_size.is_power_of_two() || options.tile_size > MAX_TILE_SIZE {
            return Err(Error::invalid_argument(format!(
                "tile size must be a power of two within 1..={MAX_TILE_SIZE}"
            )));
        }
        if options.zoom_range.min > options.zoom_range.max || options.zoom_range.max > 32 {
            return Err(Error::invalid_argument("tile zoom range must be ordered and within 0..=32"));
        }
        let invalidator = TileInvalidator::default();
        let instance = Instance { options, provider: Box::new(provider), invalidator: invalidator.clone() };
        let source = self.0.style_type().create_source(id, "{}").with_description(Some(Arc::new(instance)));
        Ok((source, invalidator))
    }
}

impl Map {
    /// Adds a [`SimpleTileSource`] of a type registered in this map's registry.
    /// The returned handle can invalidate tiles from any thread.
    pub fn add_simple_tile_source(
        &mut self,
        id: &str,
        ty: SimpleTileSourceType,
        options: SimpleTileOptions,
        provider: impl SimpleTileSource,
    ) -> Result<TileInvalidator, Error> {
        let style = ty.0.style_type();
        if !self
            .registry()
            .source_type(style.info().name)
            .is_some_and(|registered| std::ptr::addr_eq(registered.style(), style))
        {
            return Err(Error::invalid_argument("tile source type is not registered on this map"));
        }
        let (source, invalidator) = ty.source(id, options, provider)?;
        self.add_source(source)?;
        Ok(invalidator)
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

type Answer = Result<TileReply, Error>;
type Cancel = Box<dyn FnOnce() + Send>;
type Subscriber = Replier<Box<dyn Any + Send>>;
// Release the lock before calling or dropping callbacks: a captured TileRequest locks it on drop.
type Tiles = Mutex<HashMap<CanonicalTileID, Entry>>;

struct Pending {
    load: u64,
    cancel: Option<Cancel>,
}

#[derive(Default)]
struct Entry {
    copies: Vec<Subscriber>,
    pending: Option<Pending>,
    answer: Option<Answer>,
}

/// A single fetch. Call [`respond`](Self::respond) once, from any thread.
/// Dropping an unanswered request fails the tile unless it was cancelled.
pub struct TileRequest {
    id: CanonicalTileID,
    world: WorldMapping,
    load: u64,
    tiles: Weak<Tiles>,
}

impl TileRequest {
    /// The tile in the source's scheme.
    #[must_use]
    pub fn id(&self) -> CanonicalTileID {
        self.id
    }

    /// The projection in which to cut geographic features.
    #[must_use]
    pub fn world(&self) -> &WorldMapping {
        &self.world
    }

    /// Whether the engine has stopped waiting for this fetch.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.tiles.upgrade().is_none_or(|tiles| {
            tiles.lock().get(&self.id).and_then(|entry| entry.pending.as_ref()).is_none_or(|p| p.load != self.load)
        })
    }

    /// Installs a cancellation callback, replacing any previous one.
    /// Runs on the cancelling thread, or immediately if already cancelled.
    pub fn on_cancel(&self, callback: impl FnOnce() + Send + 'static) {
        if let Some(tiles) = self.tiles.upgrade() {
            let mut entries = tiles.lock();
            if let Some(pending) = entries.get_mut(&self.id).and_then(|entry| entry.pending.as_mut())
                && pending.load == self.load
            {
                let old = pending.cancel.replace(Box::new(callback));
                drop(entries);
                drop(old);
                return;
            }
        }
        callback();
    }

    /// Answers this fetch. A late answer after cancellation has no effect.
    pub fn respond(mut self, answer: Result<TileReply, Error>) {
        self.finish(answer);
    }

    fn finish(&mut self, answer: Answer) {
        let Some(tiles) = std::mem::take(&mut self.tiles).upgrade() else { return };
        let mut entries = tiles.lock();
        let Some(entry) = entries.get_mut(&self.id) else { return };
        let Some(pending) = entry.pending.take_if(|pending| pending.load == self.load) else { return };
        entry.answer = Some(answer);
        let copies = entry.copies.clone();
        drop(entries);
        drop(pending);
        for copy in copies {
            copy.send(Box::new(()));
        }
    }
}

impl Drop for TileRequest {
    fn drop(&mut self) {
        if self.tiles.strong_count() != 0 {
            self.finish(Err(Error::failed("tile request dropped without a reply")));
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
        self.remove(|entries| entries.remove(&id).into_iter().collect());
    }

    /// Invalidates every tile of this source.
    pub fn invalidate_all(&self) {
        self.remove(|entries| entries.drain().map(|(_, entry)| entry).collect());
    }

    fn remove(&self, remove: impl Fn(&mut HashMap<CanonicalTileID, Entry>) -> Vec<Entry>) {
        let renderers: Vec<_> = self.0.lock().iter().filter_map(Weak::upgrade).collect();
        for tiles in renderers {
            let removed = remove(&mut tiles.lock());
            for entry in removed {
                if let Some(cancel) = entry.pending.and_then(|p| p.cancel) {
                    cancel();
                }
                for copy in entry.copies {
                    copy.send(Box::new(()));
                }
            }
        }
    }
}

struct Instance {
    options: SimpleTileOptions,
    provider: Box<dyn SimpleTileSource>,
    invalidator: TileInvalidator,
}

fn instance(source: &Source) -> Option<&Instance> {
    source.data().description()?.downcast_ref()
}

struct Handler(SourceKind);

impl DynamicSourceHandler for Handler {
    fn supply(&self, _source: &Source) -> Box<dyn DynamicOrigin> {
        Box::new(Origin { kind: self.0, source: None, world: None, tiles: Arc::default() })
    }

    fn attribution(&self, source: &Source) -> Option<String> {
        instance(source)?.options.attribution.clone()
    }
}

struct Origin {
    kind: SourceKind,
    source: Option<Source>,
    world: Option<WorldMapping>,
    tiles: Arc<Tiles>,
}

struct Subscription {
    id: CanonicalTileID,
    load: u64,
    tiles: Arc<Tiles>,
}

impl Drop for Subscription {
    fn drop(&mut self) {
        let mut entries = self.tiles.lock();
        let Some(entry) = entries.get_mut(&self.id) else { return };
        entry.copies.retain(|copy| copy.load != self.load);
        if entry.copies.is_empty() {
            let removed = entries.remove(&self.id);
            drop(entries);
            if let Some(cancel) = removed.and_then(|e| e.pending).and_then(|p| p.cancel) {
                cancel();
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
        let instance = instance(source)?;
        let world = &update.map().world;
        if self.source.as_ref().is_none_or(|old| old.instance() != source.instance())
            || self.world.as_ref() != Some(world)
        {
            self.world = Some(world.clone());
            self.source = Some(source.clone());
            update.clear_tiles();
            self.tiles = Arc::default();
            let mut renderers = instance.invalidator.0.lock();
            renderers.retain(|renderer| renderer.strong_count() > 0);
            renderers.push(Arc::downgrade(&self.tiles));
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
        if cx.necessity() == TileNecessity::Optional {
            if let Some(sub) = subscription.as_ref()
                && self.tiles.lock().get(&sub.id).is_some_and(|entry| entry.pending.is_some())
            {
                *subscription = None;
                cx.keep_data();
            }
            return;
        }
        if subscription.is_some() {
            return;
        }
        let (Some(instance), Some(world)) = (self.source.as_ref().and_then(instance), &self.world) else { return };
        let mut id = cx.id().canonical;
        if instance.options.scheme == Scheme::Tms {
            id.y = ((1u64 << id.z) - 1) as u32 - id.y;
        }
        cx.reload();
        let copy = cx.begin_load();
        let load = copy.load;
        *subscription = Some(Subscription { id, load, tiles: Arc::clone(&self.tiles) });
        let mut entries = self.tiles.lock();
        let entry = entries.entry(id).or_default();
        entry.copies.push(copy.clone());
        if entry.answer.is_some() {
            drop(entries);
            copy.send(Box::new(()));
        } else if entry.pending.is_none() {
            entry.pending = Some(Pending { load, cancel: None });
            drop(entries);
            instance.provider.fetch(TileRequest { id, world: world.clone(), load, tiles: Arc::downgrade(&self.tiles) });
        }
    }

    fn receive(&mut self, tile: &mut dyn Any, _: Box<dyn Any + Send>, cx: &mut DynamicLoadContext<'_, '_>) {
        let Some(subscription) = tile.downcast_mut::<Option<Subscription>>() else { return };
        let Some(sub) = subscription.as_ref() else { return };
        // Look up the answer at consumption time. An invalidation can overtake
        // a queued reply, even when a replacement fetch already answered.
        let answer = self
            .tiles
            .lock()
            .get(&sub.id)
            .filter(|entry| entry.copies.iter().any(|copy| copy.load == sub.load))
            .and_then(|entry| entry.answer.clone());
        let Some(answer) = answer else {
            *subscription = None;
            cx.changed();
            return;
        };
        match answer {
            Ok(TileReply::Geometry(data)) => cx.deliver(Some(DynamicTileItem::Geometry(data))),
            Ok(TileReply::Raster(data)) => cx.deliver(Some(DynamicTileItem::Raster(data))),
            Ok(TileReply::Dem(data)) => cx.deliver(Some(DynamicTileItem::Dem(data))),
            Ok(TileReply::Empty) => cx.deliver(None),
            Ok(TileReply::Missing) => cx.missing(),
            Err(error) => cx.fail(error),
        }
    }
}
