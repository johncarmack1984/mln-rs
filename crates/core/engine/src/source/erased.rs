//! The source type contract erased: the registry holds each source type as
//! `Arc<dyn ErasedSourceType>`, and the tile store holds each source's origin
//! as `Box<dyn ErasedOrigin>`.

use std::any::Any;
use std::marker::PhantomData;
use std::sync::Arc;

use mln_style::Source;
use mln_style::bitmap::PremultipliedImage;
use mln_style::crs::WorldMapping;
use mln_style::error::Error;
use mln_style::source::{ErasedDescription, ErasedStyleSourceType, SourceData, style_source_entry};
use mln_style::tileset::Tileset;

use crate::query::FeatureExtensionValue;
use crate::source::{
    Cover, Described, Load, LoadContext, MapSettings, OfflineResources, OriginUpdate, Respond, SourceType, Supplied,
    TileKind, TileOrigin, WorldCopy,
};
use crate::storage::Data;
use crate::tile_store::source_tiles::SourceTiles;
use crate::tile_store::store::StoreContext;
use crate::tile_store::tile::TileNecessity;
use crate::tile_store::tile_mut::{CopyAnswer, TileMut};

/// A job that describes a source's fetched data, answering through the
/// [`Respond`] it takes.
pub(crate) type DescribeJob = Box<dyn FnOnce(Respond<Described<ErasedDescription>>) + Send>;

/// A job that describes a source's decoded image.
pub(crate) type DescribeImageJob = Box<dyn FnOnce(PremultipliedImage) -> Described<ErasedDescription> + Send>;

/// A source type, whichever it is (static [`SourceType`] or runtime
/// [`TileSourceType`](crate::source::TileSourceType)).
pub(crate) trait ErasedSourceType: Send + Sync + 'static {
    /// The style half, which a style parses against.
    fn style(&self) -> Arc<dyn ErasedStyleSourceType>;
    fn supply(&self, source: &Source) -> Supplied;
    fn plan_load(&self, source: &Source) -> Load<ErasedDescription> {
        let _ = source;
        Load::Done
    }
    fn describes_in_background(&self) -> bool {
        false
    }
    fn describes_in_world(&self) -> bool {
        false
    }
    fn describe_job(&self, source: &Source, _world: &WorldMapping, _data: Option<Data>) -> DescribeJob {
        let name = source.info().name().to_owned();
        Box::new(move |respond| respond(Err(Error::failed(format!("a {name} source fetches nothing")))))
    }
    fn describe_image_job(&self, source: &Source) -> DescribeImageJob {
        let name = source.info().name().to_owned();
        Box::new(move |_image| Err(Error::failed(format!("a {name} source fetches no image"))))
    }
    fn metadata_changed(&self, _previous: &Source, _source: &Source) -> bool {
        false
    }
    fn attribution(&self, _source: &Source) -> Option<String> {
        None
    }
    #[cfg_attr(not(feature = "sqlite-cache"), expect(dead_code, reason = "only offline downloads ask"))]
    fn offline(&self, _source: &Source) -> OfflineResources {
        OfflineResources::None
    }
    #[cfg_attr(not(feature = "sqlite-cache"), expect(dead_code, reason = "only offline downloads ask"))]
    fn offline_tileset(&self, source: &Source, _tilejson: &[u8]) -> Result<Tileset, String> {
        Err(format!("a {} source has no TileJSON", source.info().name()))
    }
    fn query_feature_extension(
        &self,
        _source: &Source,
        _feature: &crate::tile::feature::Feature,
        _extension: &str,
        _field: &str,
        _args: Option<&mln_style::feature::PropertyMap>,
    ) -> Result<FeatureExtensionValue, Error> {
        Ok(FeatureExtensionValue::default())
    }
}

/// The [`ErasedSourceType`] of a compile-time `T: SourceType`.
struct Entry<T>(PhantomData<fn() -> T>);

fn erase<D: Send + Sync + 'static>(description: D) -> ErasedDescription {
    Arc::new(description)
}

fn data<T: SourceType>(source: &Source) -> Option<&SourceData<T::Style>> {
    SourceData::<T::Style>::recover(source)
}

fn description<T: SourceType>(source: &Source) -> Option<&T::Description> {
    data::<T>(source)?.description::<T::Description>()
}

impl<T: SourceType> ErasedSourceType for Entry<T> {
    fn style(&self) -> Arc<dyn ErasedStyleSourceType> {
        style_source_entry::<T::Style>()
    }

    fn supply(&self, source: &Source) -> Supplied {
        T::supply(source).0
    }

    fn plan_load(&self, source: &Source) -> Load<ErasedDescription> {
        let Some(data) = data::<T>(source) else { return Load::Done };
        match T::load(data) {
            Load::Done => Load::Done,
            Load::Ready(description) => Load::Ready(erase(description)),
            Load::Describe => Load::Describe,
            Load::Fetch(fetch) => Load::Fetch(fetch),
        }
    }

    fn describes_in_background(&self) -> bool {
        T::DESCRIBES_IN_BACKGROUND
    }

    fn describes_in_world(&self) -> bool {
        T::DESCRIBES_IN_WORLD
    }

    fn describe_job(&self, source: &Source, world: &WorldMapping, data: Option<Data>) -> DescribeJob {
        let options = self::data::<T>(source).map(|source| source.options.clone());
        let world = world.clone();
        Box::new(move |respond| {
            let Some(options) = options else {
                respond(Err(Error::failed("a source of another type")));
                return;
            };
            T::describe(&options, &world, data, Box::new(move |described| respond(described.map(|d| d.map(erase)))));
        })
    }

    fn describe_image_job(&self, source: &Source) -> DescribeImageJob {
        let options = data::<T>(source).map(|source| source.options.clone());
        Box::new(move |image| {
            let options = options.ok_or_else(|| Error::failed("a source of another type"))?;
            T::describe_image(&options, image).map(|d| d.map(erase))
        })
    }

    fn metadata_changed(&self, previous: &Source, source: &Source) -> bool {
        data::<T>(previous).is_some()
            && data::<T>(source).is_some()
            && T::metadata_changed(description::<T>(previous), description::<T>(source))
    }

    fn attribution(&self, source: &Source) -> Option<String> {
        T::attribution(data::<T>(source)?)
    }

    fn offline(&self, source: &Source) -> OfflineResources {
        data::<T>(source).map(T::offline).unwrap_or_default()
    }

    fn offline_tileset(&self, source: &Source, tilejson: &[u8]) -> Result<Tileset, String> {
        let data = data::<T>(source).ok_or_else(|| "a source of another type".to_owned())?;
        T::offline_tileset(data, tilejson)
    }

    fn query_feature_extension(
        &self,
        source: &Source,
        feature: &crate::tile::feature::Feature,
        extension: &str,
        field: &str,
        args: Option<&mln_style::feature::PropertyMap>,
    ) -> Result<FeatureExtensionValue, Error> {
        T::query_feature_extension(source, feature, extension, field, args)
    }
}

/// The source type `T` as an `Arc<dyn ErasedSourceType>`.
pub(crate) fn entry<T: SourceType>() -> Arc<dyn ErasedSourceType> {
    Arc::new(Entry::<T>(PhantomData))
}

/// What an origin's update takes in, whatever its type.
pub(crate) struct UpdateParts<'a> {
    pub(crate) source: &'a Source,
    pub(crate) tiles: &'a mut SourceTiles,
    pub(crate) ctx: &'a mut StoreContext,
    pub(crate) map: &'a MapSettings,
    pub(crate) needs_relayout: bool,
}

/// A tile origin, whichever its type.
pub(crate) trait ErasedOrigin {
    fn kind(&self) -> TileKind;
    fn source_version(&self) -> u64;
    fn update(&mut self, parts: UpdateParts<'_>) -> Option<Cover>;
    fn start(&mut self, copy: Option<(&dyn Any, Option<CopyAnswer>)>, tile: &mut TileMut<'_>) -> Box<dyn Any>;
    fn receive(&mut self, state: &mut dyn Any, reply: Box<dyn Any + Send>, tile: &mut TileMut<'_>);
    fn set_necessity(&mut self, state: &mut dyn Any, previous: Option<TileNecessity>, tile: &mut TileMut<'_>);
    fn refresh(&mut self, state: &mut dyn Any, tile: &mut TileMut<'_>) -> bool;
    fn retry(&mut self, state: &mut dyn Any, tile: &mut TileMut<'_>);
    fn failed(&mut self, state: &mut dyn Any, tile: &mut TileMut<'_>);
}

/// `state` as a tile's state of `O`'s, which every tile of a source has.
pub(crate) fn typed<O: TileOrigin + ?Sized>(state: &mut dyn Any) -> Option<&mut O::Tile> {
    let typed = state.downcast_mut();
    debug_assert!(typed.is_some(), "a tile's state is of its source's origin");
    typed
}

impl<O: TileOrigin> ErasedOrigin for O {
    fn kind(&self) -> TileKind {
        TileOrigin::kind(self)
    }

    fn source_version(&self) -> u64 {
        TileOrigin::source_version(self)
    }

    fn update(&mut self, parts: UpdateParts<'_>) -> Option<Cover> {
        TileOrigin::update(self, &mut OriginUpdate { parts, origin: PhantomData })
    }

    fn start(&mut self, copy: Option<(&dyn Any, Option<CopyAnswer>)>, tile: &mut TileMut<'_>) -> Box<dyn Any> {
        let copy = copy.and_then(|(state, answer)| Some(WorldCopy { state: state.downcast_ref()?, answer }));
        Box::new(TileOrigin::start(self, &mut LoadContext::new(tile), copy))
    }

    fn receive(&mut self, state: &mut dyn Any, reply: Box<dyn Any + Send>, tile: &mut TileMut<'_>) {
        if let (Some(state), Ok(reply)) = (typed::<O>(state), reply.downcast::<O::Reply>()) {
            TileOrigin::receive(self, state, *reply, &mut LoadContext::new(tile));
        }
    }

    fn set_necessity(&mut self, state: &mut dyn Any, previous: Option<TileNecessity>, tile: &mut TileMut<'_>) {
        if let Some(state) = typed::<O>(state) {
            TileOrigin::set_necessity(self, state, previous, &mut LoadContext::new(tile));
        }
    }

    fn refresh(&mut self, state: &mut dyn Any, tile: &mut TileMut<'_>) -> bool {
        typed::<O>(state).is_none_or(|state| TileOrigin::refresh(self, state, &mut LoadContext::new(tile)))
    }

    fn retry(&mut self, state: &mut dyn Any, tile: &mut TileMut<'_>) {
        if let Some(state) = typed::<O>(state) {
            TileOrigin::retry(self, state, &mut LoadContext::new(tile));
        }
    }

    fn failed(&mut self, state: &mut dyn Any, tile: &mut TileMut<'_>) {
        if let Some(state) = typed::<O>(state) {
            TileOrigin::failed(self, state, &mut LoadContext::new(tile));
        }
    }
}
