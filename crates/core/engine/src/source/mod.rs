//! The source contract: how a source type's sources load, what they supply
//! the renderer, and how a tile origin loads their tiles.
//!
//! A source type has two halves:
//! - a [`StyleSourceType`] in `mln_style` (or a runtime-defined
//!   [`CustomStyleSourceType`](mln_style::source::CustomStyleSourceType) for
//!   [`TileSourceType`]);
//! - an engine half implementing [`SourceType`] (or [`TileSourceType`]) that
//!   loads the source's description and supplies either a [`TileOrigin`] or a
//!   single [`SourceImage`].
//!
//! A [`TileOrigin`] is non-generic over tile kind: it reports its
//! [`TileKind`] and delivers [`TilePayload`] values through [`LoadContext`],
//! updates retained tiles via [`TileOrigin::source_version`] and
//! [`TileOrigin::refresh`], and receives [`TileOrigin::set_necessity`] when a
//! tile's necessity changes.

use std::marker::PhantomData;
use std::sync::Arc;

use mln_style::Source;
use mln_style::bitmap::PremultipliedImage;
use mln_style::crs::WorldMapping;
use mln_style::error::Error;
use mln_style::geo::{LatLng, LatLngBounds};
use mln_style::layer::SourceKind;
use mln_style::range::Range;
use mln_style::source::{SourceData, StyleSourceType};
use mln_style::tileset::{RasterEncoding, Tileset};

use crate::exec::pool::Pool;
use crate::map::MapMode;
use crate::query::FeatureExtensionValue;
use crate::source::erased::{ErasedOrigin, UpdateParts, typed};
use crate::storage::resource::RequestOrder;
use crate::storage::{Data, FileSource};
use crate::tile::{OverscaledTileID, TileData};
use crate::tile_store::inbox::{InboxSender, TileEvent};
pub use crate::tile_store::loading::TileTimes;
pub use crate::tile_store::tile::{TileNecessity, TileOperation};
use crate::tile_store::tile_mut::{CopyAnswer, TileMut};
use crate::worker::job::TileKey;

mod custom;
pub(crate) mod erased;
mod loading;
pub(crate) mod render_image_source;
pub(crate) mod render_source;
pub(crate) mod source_state;
#[cfg(test)]
mod tests;

pub use custom::{TileInvalidator, TileReply, TileRequest, TileSelection, TileSourceOptions, TileSourceType};
pub use loading::{Described, Fetch, Load, OfflineResources, Respond};

/// The options of a source of the type `T`.
pub type OptionsOf<T> = <<T as SourceType>::Style as StyleSourceType>::Options;

/// What kind of tile data a [`TileOrigin`] supplies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TileKind {
    /// Vector or GeoJSON features laid out into layer buckets.
    Geometry,
    /// Encoded raster tile images.
    Raster,
    /// Encoded elevation (DEM) tile images.
    Dem,
}

impl TileKind {
    /// Converts a style [`SourceKind`] into a [`TileKind`], returning `None`
    /// for `SourceKind::None` and `SourceKind::Any`.
    #[must_use]
    pub const fn from_source_kind(kind: SourceKind) -> Option<Self> {
        match kind {
            SourceKind::Geometry => Some(TileKind::Geometry),
            SourceKind::Raster => Some(TileKind::Raster),
            SourceKind::RasterDem => Some(TileKind::Dem),
            SourceKind::None | SourceKind::Any => None,
        }
    }
}

/// Tile data delivered by a [`TileOrigin`] to a tile's [`LoadContext`].
#[derive(Clone)]
pub enum TilePayload {
    /// Vector/GeoJSON tile features laid out into layer buckets.
    Geometry(TileData),
    /// Encoded raster or raster-dem tile image bytes.
    Image(Data),
}

impl TilePayload {
    /// Human-readable kind label for diagnostic errors.
    const fn label(&self) -> &'static str {
        match self {
            TilePayload::Geometry(_) => "Geometry",
            TilePayload::Image(_) => "Image",
        }
    }
}

/// A source type's engine half: how its sources load, what they report and
/// what they supply the renderer.
pub trait SourceType: Send + Sync + 'static {
    /// The style half: the type's name, its kind of data and its options.
    type Style: StyleSourceType;

    /// What loading a source finds: a tileset, GeoJSON data, an image. The
    /// style holds it in [`SourceData::description`].
    type Description: Send + Sync + 'static;

    /// Whether [`describe`](Self::describe) runs on the thread pool rather
    /// than on the map's thread, for work such as indexing GeoJSON.
    const DESCRIBES_IN_BACKGROUND: bool = false;

    /// Whether a description depends on the map's world square, as GeoJSON
    /// tiled there does: the map then describes the source again when the
    /// style's projection changes the world.
    const DESCRIBES_IN_WORLD: bool = false;

    /// How `source`'s description loads for its current options. The map
    /// asks again whenever [`SourceData::load`] grows.
    fn load(_source: &SourceData<Self::Style>) -> Load<Self::Description> {
        Load::Done
    }

    /// Turns `data`, the fetched resource of a [`Fetch::Source`], into the
    /// description of a source of `options` in `world`, answering through
    /// `respond`, at once or later.
    fn describe(
        _options: &OptionsOf<Self>,
        _world: &WorldMapping,
        _data: Option<Data>,
        respond: Respond<Described<Self::Description>>,
    ) {
        respond(Err(Error::failed(format!("a {} source fetches nothing", Self::Style::INFO.name()))));
    }

    /// Turns `image`, the decoded image of a [`Fetch::Image`], into the
    /// description of a source of `options`.
    fn describe_image(_options: &OptionsOf<Self>, _image: PremultipliedImage) -> Described<Self::Description> {
        Err(Error::failed(format!("a {} source fetches no image", Self::Style::INFO.name())))
    }

    /// Whether `new`, a loaded description that replaces `old`, changes what
    /// the source says about itself, such as a tileset's tiles and
    /// attribution, which the map reports as a change of the source.
    #[must_use]
    fn metadata_changed(_old: Option<&Self::Description>, _new: Option<&Self::Description>) -> bool {
        false
    }

    /// The source's attribution, as its style or its description gives it.
    fn attribution(_source: &SourceData<Self::Style>) -> Option<String> {
        None
    }

    /// What an offline download fetches for the source.
    fn offline(_source: &SourceData<Self::Style>) -> OfflineResources {
        OfflineResources::None
    }

    /// The tileset that an offline download takes the source's tiles from,
    /// once the TileJSON that [`OfflineResources::TileJson`] named arrived.
    fn offline_tileset(_source: &SourceData<Self::Style>, _tilejson: &[u8]) -> Result<Tileset, String> {
        Err(format!("a {} source has no TileJSON", Self::Style::INFO.name()))
    }

    /// What `source`, a source of the type, supplies the renderer, which
    /// makes it once, as the source joins the renderer's style.
    fn supply(source: &Source) -> Supply;

    /// The `field` of the extension `extension` of `feature`, a feature
    /// that a query found in a tile of `source`, with `args`.
    fn query_feature_extension(
        _source: &Source,
        _feature: &crate::tile::feature::Feature,
        _extension: &str,
        _field: &str,
        _args: Option<&mln_style::feature::PropertyMap>,
    ) -> Result<FeatureExtensionValue, Error> {
        Ok(FeatureExtensionValue::default())
    }
}

/// What a source supplies the renderer: tiles loaded by a [`TileOrigin`], or
/// one image at four coordinates.
pub struct Supply(pub(crate) Supplied);

pub(crate) enum Supplied {
    Tiles(Box<dyn ErasedOrigin>),
    Image(ImageOf),
}

/// The image of a source, if it is one of the type's.
pub(crate) type ImageOf = fn(&Source) -> Option<SourceImage>;

impl Supply {
    /// Tiles whose data comes from `origin`.
    #[must_use]
    pub fn tiles<O: TileOrigin>(origin: O) -> Self {
        Supply(Supplied::Tiles(Box::new(origin)))
    }

    /// One image, which `image_of` reads from each version of the source.
    #[must_use]
    pub fn image(image_of: ImageOf) -> Self {
        Supply(Supplied::Image(image_of))
    }
}

/// An image at coordinates: what an image source shows.
#[derive(Clone, Debug)]
pub struct SourceImage {
    /// The image, `None` until it arrives or for a source without one. The
    /// renderer uploads it again when it's another allocation.
    pub image: Option<Arc<PremultipliedImage>>,
    /// The image's corners: top left, top right, bottom right, bottom left.
    pub coordinates: [LatLng; 4],
}

/// What a source's tiles cover, and how the views they draw choose them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cover {
    /// The size of the tiles, in pixels.
    pub tile_size: u16,
    /// The zoom levels that have tiles of their own.
    pub zoom_range: Range<u8>,
    /// The bounds outside which there are no tiles.
    pub bounds: Option<LatLngBounds>,
    /// Whether the tiles that cover a view are of the zoom level nearest the
    /// view's, as for raster tiles, rather than the level below it.
    pub round_zoom: bool,
    /// Whether a view past the highest zoom level that has tiles asks for
    /// overscaled tiles of its own zoom, rather than drawing that level's
    /// tiles larger.
    pub overscale: bool,
    /// Whether, in continuous mode, the map first loads tiles a few zoom
    /// levels below the view's, and keeps the globe's lowest level loaded.
    pub prefetch: bool,
    /// Whether the tiles' geometry lays out in the update that delivers it,
    /// on the renderer's thread, rather than on the tile workers.
    pub synchronous: bool,
}

/// Where a source's tiles get their data: what each tile has of the
/// source's data, and how it loads.
pub trait TileOrigin: 'static {
    /// What the origin keeps of each tile. The engine drops it as the tile
    /// goes, which lets go of what it holds, such as a request or a
    /// subscription.
    type Tile: 'static;

    /// What a tile's load gets back, which [`receive`](Self::receive) takes in.
    type Reply: Send + 'static;

    /// The kind of tiles this origin supplies.
    fn kind(&self) -> TileKind;

    /// Monotonic version counter of source-wide data or parameters. Whenever this
    /// advances past a retained tile's recorded version, the engine calls
    /// [`refresh`](Self::refresh) on that tile.
    fn source_version(&self) -> u64 {
        0
    }

    /// Takes in the source as the style has it now, before the cover's
    /// update, in each of the renderer's updates. Returns what the tiles
    /// cover, or `None` while the source has nothing to make tiles from.
    fn update(&mut self, update: &mut OriginUpdate<'_, Self>) -> Option<Cover>;

    /// Starts a new tile and returns the origin's state of it.
    fn start(
        &mut self,
        cx: &mut LoadContext<'_, '_, Self::Reply>,
        copy: Option<WorldCopy<'_, Self::Tile>>,
    ) -> Self::Tile;

    /// Takes in `reply`, which came for the tile's latest load.
    fn receive(&mut self, tile: &mut Self::Tile, reply: Self::Reply, cx: &mut LoadContext<'_, '_, Self::Reply>);

    /// Called on first assignment (`previous` is `None`) and whenever a tile's
    /// necessity changes (`previous != Some(cx.necessity())`).
    fn set_necessity(
        &mut self,
        _tile: &mut Self::Tile,
        _previous: Option<TileNecessity>,
        _cx: &mut LoadContext<'_, '_, Self::Reply>,
    ) {
    }

    /// Called when a retained tile's recorded `source_version` lags behind
    /// [`Self::source_version`]. Returns `true` if the tile has caught up to
    /// the current version (updating its recorded version), or `false` to be
    /// called again once pending work completes / on the next update.
    fn refresh(&mut self, _tile: &mut Self::Tile, _cx: &mut LoadContext<'_, '_, Self::Reply>) -> bool {
        true
    }

    /// The engine retries the required tile's failed loads before each still image.
    fn retry(&mut self, _tile: &mut Self::Tile, _cx: &mut LoadContext<'_, '_, Self::Reply>) {}

    /// The engine couldn't lay out or decode what the tile last took in.
    fn failed(&mut self, _tile: &mut Self::Tile, _cx: &mut LoadContext<'_, '_, Self::Reply>) {}
}

/// What the map says of its tiles, which an origin reads as it updates
/// ([`OriginUpdate::map`]).
#[derive(Clone)]
pub struct MapSettings {
    pub mode: MapMode,
    pub pixel_ratio: f32,
    pub world: WorldMapping,
    pub max_zoom: f64,
    pub file_source: Option<Arc<dyn FileSource>>,
}

impl std::fmt::Debug for MapSettings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MapSettings")
            .field("mode", &self.mode)
            .field("pixel_ratio", &self.pixel_ratio)
            .field("world", &self.world)
            .field("max_zoom", &self.max_zoom)
            .field("file_source", &self.file_source.as_ref().map(|_| format_args!("..")))
            .finish()
    }
}

/// A [`TileOrigin`]'s update: the source as the style has it, what the map
/// says of its tiles, and the tiles, which the origin can clear or load again.
pub struct OriginUpdate<'a, O: TileOrigin + ?Sized> {
    pub(crate) parts: UpdateParts<'a>,
    pub(crate) origin: PhantomData<fn(&mut O)>,
}

impl<'a, O: TileOrigin + ?Sized> OriginUpdate<'a, O> {
    /// The source as the style has it now.
    #[must_use]
    pub fn source(&self) -> &'a Source {
        self.parts.source
    }

    /// What the map says of its tiles.
    #[must_use]
    pub fn map(&self) -> &MapSettings {
        self.parts.map
    }

    /// The renderer's thread pool.
    #[must_use]
    pub fn pool(&self) -> &Pool {
        self.parts.ctx.pool.pool()
    }

    /// Whether the source's tiles lay out again.
    #[must_use]
    pub fn needs_relayout(&self) -> bool {
        self.parts.needs_relayout
    }

    /// Lets go of every tile.
    pub fn clear_tiles(&mut self) {
        self.parts.tiles.clear_all(self.parts.ctx);
    }

    /// Lets go of the cached tiles, those the view no longer needs.
    pub fn clear_cache(&mut self) {
        self.parts.tiles.reduce_memory_use(self.parts.ctx);
    }

    /// Sets how a raster-dem source's pixels encode elevations.
    pub fn set_encoding(&mut self, encoding: RasterEncoding) {
        self.parts.tiles.info.dem_encoding = encoding;
    }

    /// Changes each tile of the cover (not the cache) that `filter` picks,
    /// through `f`, which gets the origin's tile state.
    pub fn update_tiles(
        &mut self,
        filter: impl Fn(&OverscaledTileID) -> bool,
        mut f: impl FnMut(&mut O::Tile, &mut LoadContext<'_, '_, O::Reply>),
    ) {
        self.parts.tiles.update_each(
            self.parts.ctx,
            |slot| !slot.place().is_cached() && filter(&slot.tile.id),
            |tile| {
                tile.with_state(|state, tile| {
                    if let Some(state) = typed::<O>(state) {
                        f(state, &mut LoadContext::new(tile));
                    }
                });
            },
        );
    }
}

/// A tile, as a [`TileOrigin`]'s hook sees it: what the engine knows of it,
/// and what the origin can do to it.
pub struct LoadContext<'a, 't, R> {
    tile: &'a mut TileMut<'t>,
    reply: PhantomData<fn(R)>,
}

impl<'a, 't, R> LoadContext<'a, 't, R> {
    pub(crate) fn new(tile: &'a mut TileMut<'t>) -> Self {
        LoadContext { tile, reply: PhantomData }
    }

    /// The tile's id, with its world copy and the zoom it draws at.
    #[must_use]
    pub fn id(&self) -> &OverscaledTileID {
        &self.tile.tile().id
    }

    /// How much the view needs the tile now.
    #[must_use]
    pub fn necessity(&self) -> TileNecessity {
        self.tile.tile().load.necessity()
    }

    /// When the tile's requests start among those that wait for a connection.
    #[must_use]
    pub fn order(&self) -> RequestOrder {
        self.tile.tile().load.order.clone()
    }

    /// Sets when the tile's data was modified, when it expires, and until
    /// when it may be shown, which the engine's cache keeps to.
    pub fn set_times(&mut self, times: TileTimes) {
        self.tile.tile_mut().load.times = times;
    }

    /// Whether the tile can draw, if only some of its layers.
    #[must_use]
    pub fn is_renderable(&self) -> bool {
        self.tile.tile().is_renderable()
    }

    /// Whether the tile's layout/decode pipeline is currently active.
    #[must_use]
    pub fn is_pipeline_active(&self) -> bool {
        self.tile.tile().pipeline.is_active()
    }

    /// Starts a load, the tile's latest from now on, whose replies the
    /// returned replier sends.
    pub fn begin_load(&mut self) -> Replier<R> {
        let load = self.tile.begin_load();
        let tile = self.tile.key();
        Replier { inbox: self.tile.store().inbox.clone(), tile, load, reply: PhantomData }
    }

    /// Marks the tile as reloading while keeping its currently shown contents
    /// visible until the replacement answer arrives.
    pub fn reload(&mut self) {
        self.tile.reload();
    }

    /// Gives the tile what a load brought, which it lays out or decodes;
    /// `None` settles an empty tile inline without hitting a worker.
    ///
    /// Delivering a payload whose variant does not match the origin's
    /// [`TileKind`] fails the tile instead of settling it.
    pub fn deliver(&mut self, payload: Option<TilePayload>) {
        match (self.tile.tile_kind(), payload) {
            (TileKind::Geometry, Some(TilePayload::Geometry(data))) => self.tile.take_data(Some(data)),
            (TileKind::Geometry, None) => self.tile.take_data(None),
            (TileKind::Raster | TileKind::Dem, Some(TilePayload::Image(data))) => self.tile.take_image(Some(data)),
            (TileKind::Raster | TileKind::Dem, None) => self.tile.take_image(None),
            (kind, Some(other)) => {
                self.tile.fail(Error::failed(format!(
                    "tile payload ({}) does not match tile kind ({kind:?})",
                    other.label()
                )));
            }
        }
    }

    /// A load found that the source has no tile here: a tile of another
    /// zoom level draws in its place.
    pub fn missing(&mut self) {
        self.tile.take_missing();
    }

    /// As [`missing`](Self::missing), but only a parent from zoom level
    /// `zoom` up stands in for the tile.
    pub fn missing_down_to(&mut self, zoom: u8) {
        self.tile.take_missing_down_to(Some(zoom));
    }

    /// The tile couldn't load: it keeps what it shows, and the engine
    /// reports `error`.
    pub fn fail(&mut self, error: Error) {
        self.tile.fail(error);
    }

    /// The tile's load failed and waits to be tried again.
    pub fn fail_retrying(&mut self, error: Error) {
        self.tile.fail_retrying(error);
    }

    /// A load found the tile's data unchanged.
    pub fn keep_data(&mut self) {
        self.tile.keep_data();
    }

    /// The tile has done what it can while optional, such as looking in a cache.
    pub fn tried_optional(&mut self) {
        self.tile.tile_mut().load.tried_optional = true;
    }

    /// Drops a geometry tile's data and style so it lays out anew once it has both.
    pub fn reset(&mut self) {
        self.tile.reset();
    }

    /// Reports what the tile's load did: requested from the cache or network,
    /// or loaded from either.
    pub fn report(&mut self, op: TileOperation) {
        debug_assert!(
            matches!(
                op,
                TileOperation::RequestedFromCache
                    | TileOperation::RequestedFromNetwork
                    | TileOperation::LoadFromCache
                    | TileOperation::LoadFromNetwork
            ),
            "an origin reports its loads' requests and answers, not {op:?}"
        );
        self.tile.action(op);
    }

    /// The tile changed: the renderer needs a frame.
    pub fn changed(&mut self) {
        self.tile.store_mut().changed();
    }
}

/// The same tile in another world copy, from whose contents a new tile starts
/// ([`TileOrigin::start`]).
pub struct WorldCopy<'a, T> {
    pub(crate) state: &'a T,
    pub(crate) answer: Option<CopyAnswer>,
}

impl<'a, T> WorldCopy<'a, T> {
    /// The origin's state of the copy.
    #[must_use]
    pub fn state(&self) -> &'a T {
        self.state
    }

    /// Settles the new tile on the copy's contents, returning whether the copy
    /// had data to give.
    pub fn take_into<R>(self, cx: &mut LoadContext<'_, '_, R>) -> bool {
        let Some(answer) = self.answer else {
            return false;
        };
        cx.tile.take_copy(answer);
        true
    }
}

/// Sends the replies of one of a tile's loads to the tile, from any thread.
pub struct Replier<R> {
    inbox: InboxSender,
    tile: TileKey,
    load: u64,
    reply: PhantomData<fn(R)>,
}

impl<R> Clone for Replier<R> {
    fn clone(&self) -> Self {
        Replier { inbox: self.inbox.clone(), tile: self.tile, load: self.load, reply: PhantomData }
    }
}

impl<R: Send + 'static> Replier<R> {
    /// Sends `reply`, which the tile takes in at the renderer's next update
    /// if the load is still its latest.
    pub fn send(&self, reply: R) {
        self.inbox.send(TileEvent::Load { tile: self.tile, load: self.load, reply: Box::new(reply) });
    }
}
