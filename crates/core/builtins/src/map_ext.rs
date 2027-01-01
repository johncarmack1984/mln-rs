//! Typed helpers for built-in GeoJSON and image sources on [`mln_engine::Map`].

use std::sync::Arc;

use mln_engine::Map;
use mln_style::bitmap::PremultipliedImage;
use mln_style::crs::WorldMapping;
use mln_style::error::Error;
use mln_style::expression::Functions;
use mln_style::feature::geojson::GeoJson;
use mln_style::geo::LatLng;
use mln_style::hash::HashMap;
use mln_style::source::SourceData;
use mln_style::sources::geojson::{
    ClusterProperties, GeoJSONOptions, GeoJsonSourceOptions as StyleGeoJsonSourceOptions,
};
use mln_style::sources::image::ImageSourceOptions;
use mln_style::sources::{GeoJsonSourceType, ImageSourceType};
use mln_style::types::HeightMode;
use mln_style::{Edit, Source, SourceInstance};

use crate::sources::geojson::{ClusterQueries, Features, GeoJSONData, Page, create_geojson_data_in, set_data};
use crate::sources::image::set_image;

/// Source settings that style JSON does not fix, applied by
/// [`BuiltinSourcesExt::set_style_source_options`]. `None` keeps a setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SourceOptions {
    /// Whether the source keeps its tiles out of the persistent cache.
    pub volatile: Option<bool>,
    /// Whether a GeoJSON source builds its tiles while the map renders, in
    /// place of the `synchronousUpdate` of its JSON.
    pub synchronous_tiling: Option<bool>,
}

/// The image content of an image source: a URL to load from, or decoded pixels.
#[derive(Clone, Debug)]
pub enum ImageSourceContent {
    Url(String),
    Image(PremultipliedImage),
}

/// The options of a GeoJSON source, which stay fixed for as long as the
/// style holds it. The defaults are the style specification's.
#[derive(Clone, Debug, PartialEq)]
pub struct GeoJsonSourceOptions {
    /// The lowest zoom level that the source has tiles for.
    pub min_zoom: u8,
    /// The highest zoom level that the source has tiles for, at most 24.
    pub max_zoom: u8,
    /// How far geometry simplifies, in tile pixels: finite and not negative.
    pub tolerance: f64,
    /// How far each tile reaches past its edges, in tile pixels, at most 512.
    pub buffer: u16,
    /// Whether line features carry their length, for `line-progress`.
    pub line_metrics: bool,
    /// How line layers interpret Z coordinates in meters. The default
    /// ignores Z. In a height mode a missing Z counts as zero.
    pub height_mode: Option<HeightMode>,
    /// Whether points gather into clusters.
    pub cluster: bool,
    /// How far apart points cluster, in pixels, at most 4095.
    pub cluster_radius: u16,
    /// The highest zoom level that clusters points, at most 30.
    pub cluster_max_zoom: u8,
    /// How many points make a cluster.
    pub cluster_min_points: usize,
    /// The
    /// [`clusterProperties`](https://maplibre.org/maplibre-style-spec/sources/#clusterproperties)
    /// object as JSON text.
    pub cluster_properties: Option<String>,
    /// Source attribution text, if any.
    pub attribution: Option<String>,
}

impl Default for GeoJsonSourceOptions {
    fn default() -> Self {
        Self::from_core(&GeoJSONOptions::default())
    }
}

impl GeoJsonSourceOptions {
    /// Converts `mln_style`'s [`GeoJSONOptions`] into [`GeoJsonSourceOptions`],
    /// serializing any `cluster_properties` back to JSON.
    #[must_use]
    pub fn from_core(options: &GeoJSONOptions) -> Self {
        GeoJsonSourceOptions {
            min_zoom: options.minzoom,
            max_zoom: options.maxzoom,
            tolerance: options.tolerance,
            buffer: options.buffer,
            line_metrics: options.line_metrics,
            height_mode: options.height_mode,
            cluster: options.cluster,
            cluster_radius: options.cluster_radius,
            cluster_max_zoom: options.cluster_max_zoom,
            cluster_min_points: options.cluster_min_points,
            cluster_properties: cluster_properties_json(options),
            attribution: options.attribution.clone(),
        }
    }

    /// Fails with [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind::InvalidArgument)
    /// for an option out of range.
    pub fn check(&self) -> Result<(), Error> {
        // Tiling stops at zoom 24, and a cluster ID holds its zoom level plus
        // one in five bits.
        if self.max_zoom > 24 {
            return Err(Error::invalid_argument("max_zoom must be an integer within [0, 24]"));
        }
        if self.cluster_max_zoom > 30 {
            return Err(Error::invalid_argument("cluster_max_zoom must be an integer within [0, 30]"));
        }
        if self.min_zoom > self.max_zoom {
            return Err(Error::invalid_argument("min_zoom must be less than or equal to max_zoom"));
        }
        if !self.tolerance.is_finite() || self.tolerance < 0.0 {
            return Err(Error::invalid_argument("tolerance must be finite and non-negative"));
        }
        if self.buffer > 512 {
            return Err(Error::invalid_argument("buffer must be at most 512"));
        }
        if self.cluster_radius > 4095 {
            return Err(Error::invalid_argument("cluster_radius must be at most 4095"));
        }
        Ok(())
    }

    /// Converts these options to `mln_style`'s [`GeoJSONOptions`], validating
    /// bounds and parsing any `cluster_properties` expressions against
    /// `functions`.
    pub fn to_core(&self, functions: &Arc<Functions>) -> Result<GeoJSONOptions, Error> {
        self.check()?;
        let cluster_properties = match &self.cluster_properties {
            Some(json) => parse_cluster_properties(json, functions)?,
            None => ClusterProperties::default(),
        };
        Ok(GeoJSONOptions {
            minzoom: self.min_zoom,
            maxzoom: self.max_zoom,
            tolerance: self.tolerance,
            buffer: self.buffer,
            line_metrics: self.line_metrics,
            height_mode: self.height_mode,
            cluster: self.cluster,
            cluster_radius: self.cluster_radius,
            cluster_max_zoom: self.cluster_max_zoom,
            cluster_min_points: self.cluster_min_points,
            cluster_properties,
            attribution: self.attribution.clone(),
            ..GeoJSONOptions::default()
        })
    }
}

/// The `clusterProperties` of `options` as a JSON object.
fn cluster_properties_json(options: &GeoJSONOptions) -> Option<String> {
    if options.cluster_properties.is_empty() {
        return None;
    }
    let members = options
        .cluster_properties
        .iter()
        .map(|(key, (map, reduce))| {
            let pair = mln_style::feature::Value::Array(vec![reduce.serialize(), map.serialize()]);
            (key.clone(), mln_style::conversion::value_to_json(&pair))
        })
        .collect::<mln_wire::json::Object>();
    Some(mln_wire::json::Value::Object(members).to_string())
}

/// Parses a `clusterProperties` object through the style's conversion of a
/// GeoJSON source, as its one member. Fails with
/// [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind::InvalidArgument)
/// for text that isn't such an object.
fn parse_cluster_properties(json: &str, functions: &Arc<Functions>) -> Result<ClusterProperties, Error> {
    let value = mln_wire::json::parse_str(json)
        .map_err(|error| Error::invalid_argument(format!("cluster_properties is not valid JSON: {error}")))?;
    if !value.is_object() {
        return Err(Error::invalid_argument("cluster_properties must contain a JSON object"));
    }
    let wrapper = mln_wire::json!({ "clusterProperties": value });
    let mut error = mln_style::conversion::Error::default();
    let options = mln_style::conversion::convert_geojson_options(
        &mln_style::conversion::Convertible::from(&wrapper),
        functions,
        &mut error,
    )
    .ok_or_else(|| Error::invalid_argument(format!("GeoJSON source options: {}", error.message)))?;
    Ok(options.cluster_properties)
}

/// Parses GeoJSON (a feature collection, feature, or geometry) from UTF-8 text,
/// `mln_wire` JSON bytes, or a parsed [`mln_wire::json::Value`].
///
/// Fails with [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind)
/// when `input` is not valid JSON or not a valid GeoJSON object.
pub fn parse_geojson<'a>(input: impl Into<mln_wire::json::JsonSlice<'a>>) -> Result<GeoJson, Error> {
    mln_style::feature::geojson::parse(input).map_err(|error| {
        let what = if error.is_data() { "invalid" } else { "not valid JSON" };
        Error::invalid_argument(format!("GeoJSON data is {what}: {error}"))
    })
}

fn geometry_type_name(geometry: &geo_types::Geometry<f64>) -> &'static str {
    match geometry {
        geo_types::Geometry::Point(_) => "Point",
        geo_types::Geometry::MultiPoint(_) => "MultiPoint",
        geo_types::Geometry::Line(_) | geo_types::Geometry::LineString(_) => "LineString",
        geo_types::Geometry::MultiLineString(_) => "MultiLineString",
        geo_types::Geometry::Polygon(_) | geo_types::Geometry::Rect(_) | geo_types::Geometry::Triangle(_) => "Polygon",
        geo_types::Geometry::MultiPolygon(_) => "MultiPolygon",
        geo_types::Geometry::GeometryCollection(_) => "GeometryCollection",
    }
}

/// Clustering reads a feature collection of points, so a clustered source
/// refuses other data up front, naming what it found. An empty collection
/// holds nothing to cluster. A source's filter (`filtered`) may drop non-point
/// features, so the build checks those it keeps.
pub fn check_clusterable(geojson: &GeoJson, filtered: bool) -> Result<(), Error> {
    let features = match geojson {
        GeoJson::FeatureCollection { features } => features,
        other => {
            let found = if matches!(other, GeoJson::Feature { .. }) { "a single feature" } else { "a bare geometry" };
            return Err(Error::invalid_argument(format!(
                "clustered GeoJSON data requires a feature collection; the data is {found}"
            )));
        }
    };
    if filtered {
        return Ok(());
    }
    let is_point = |(feature, _): &(mln_style::feature::Feature<f64>, Option<Vec<f32>>)| {
        matches!(&feature.geometry, Some(geo_types::Geometry::Point(_)))
    };
    match features.iter().position(|entry| !is_point(entry)) {
        None => Ok(()),
        Some(index) => Err(Error::invalid_argument(format!(
            "clustered GeoJSON data requires point geometry on every feature; feature {index} has {} geometry",
            features[index].0.geometry.as_ref().map_or("no", geometry_type_name)
        ))),
    }
}

fn require_loaded(map: &Map) -> Result<(), Error> {
    if map.style_document_loaded() { Ok(()) } else { Err(Error::invalid_state("style is not loaded")) }
}

fn require_new_source(map: &Map, id: &str) -> Result<(), Error> {
    require_loaded(map)?;
    if map.source(id).is_some() {
        return Err(Error::already_exists(format!("source \"{id}\" already exists")));
    }
    Ok(())
}

/// Convenience methods on [`Map`] for built-in GeoJSON and image sources.
pub trait BuiltinSourcesExt {
    /// Adds a GeoJSON source `id` holding `data`, tiled or clustered in the
    /// map's current projection according to `options`.
    ///
    /// Fails with [`ErrorKind::InvalidState`](mln_style::error::ErrorKind::InvalidState)
    /// when no style is loaded,
    /// [`ErrorKind::AlreadyExists`](mln_style::error::ErrorKind::AlreadyExists)
    /// when `id` already exists, and
    /// [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind::InvalidArgument)
    /// when `options` or `data` are invalid.
    fn add_geojson_source(&mut self, id: &str, data: GeoJson, options: &GeoJsonSourceOptions) -> Result<(), Error>;

    /// Replaces the data of an existing GeoJSON source `id` with `data`,
    /// tiled or clustered in the map's current projection with the source's
    /// options.
    ///
    /// Fails with [`ErrorKind::InvalidState`](mln_style::error::ErrorKind::InvalidState)
    /// when no style is loaded,
    /// [`ErrorKind::NotFound`](mln_style::error::ErrorKind::NotFound) when `id`
    /// does not exist, and
    /// [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind::InvalidArgument)
    /// when `id` is not a GeoJSON source or `data` cannot be tiled or clustered.
    fn set_geojson_source_data(&mut self, id: &str, data: GeoJson) -> Result<(), Error>;

    /// Adds an image source `id` showing `image` at `coordinates`, its four
    /// corners clockwise from the top left.
    ///
    /// Fails with [`ErrorKind::InvalidState`](mln_style::error::ErrorKind::InvalidState)
    /// when no style is loaded and
    /// [`ErrorKind::AlreadyExists`](mln_style::error::ErrorKind::AlreadyExists)
    /// when `id` already exists.
    fn add_image_source(&mut self, id: &str, image: PremultipliedImage, coordinates: [LatLng; 4]) -> Result<(), Error>;

    /// Replaces the image of an existing image source `id`.
    ///
    /// Fails with [`ErrorKind::InvalidState`](mln_style::error::ErrorKind::InvalidState)
    /// when no style is loaded,
    /// [`ErrorKind::NotFound`](mln_style::error::ErrorKind::NotFound) when `id`
    /// does not exist, and
    /// [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind::InvalidArgument)
    /// when `id` is not an image source.
    fn set_image_source(&mut self, id: &str, image: PremultipliedImage) -> Result<(), Error>;

    /// Changes runtime source settings (`volatile`, GeoJSON `synchronous_tiling`).
    fn set_style_source_options(&mut self, id: &str, options: SourceOptions) -> Result<(), Error>;

    /// Makes an existing GeoJSON source `id` load its data from `url`.
    fn set_geojson_source_url(&mut self, id: &str, url: impl Into<String>) -> Result<(), Error>;

    /// Updates an existing image source's corner coordinates and/or image content.
    fn update_image_source(
        &mut self,
        id: &str,
        coordinates: Option<[LatLng; 4]>,
        content: Option<ImageSourceContent>,
    ) -> Result<(), Error>;

    /// The clusters and points directly under `cluster_id` in the clustered
    /// GeoJSON source `source_id` from the attached target's most recent render attempt.
    fn cluster_children(&self, source_id: &str, cluster_id: u32) -> Result<Features, Error>;

    /// A page of the points in `cluster_id` from the attached target's most recent render attempt.
    fn cluster_leaves(&self, source_id: &str, cluster_id: u32, page: Page) -> Result<Features, Error>;

    /// The zoom level where `cluster_id` from the attached target's most
    /// recent render attempt splits into two or more clusters or points.
    fn cluster_expansion_zoom(&self, source_id: &str, cluster_id: u32) -> Result<u8, Error>;
}

/// The immediate children of a cluster in `sources`.
pub fn cluster_children(
    sources: Option<&mln_style::SourceList>,
    source_id: &str,
    cluster_id: u32,
) -> Result<Features, Error> {
    query_cluster(sources, source_id, cluster_id, |_, children| Ok(children))
}

/// A page of a cluster's leaf points in `sources`.
pub fn cluster_leaves(
    sources: Option<&mln_style::SourceList>,
    source_id: &str,
    cluster_id: u32,
    page: Page,
) -> Result<Features, Error> {
    query_cluster(sources, source_id, cluster_id, |clusters, _| clusters.leaves(cluster_id, page))
}

/// The first zoom where a cluster in `sources` splits.
pub fn cluster_expansion_zoom(
    sources: Option<&mln_style::SourceList>,
    source_id: &str,
    cluster_id: u32,
) -> Result<u8, Error> {
    query_cluster(sources, source_id, cluster_id, |clusters, _| clusters.expansion_zoom(cluster_id))
}

/// Runs `read` on the clusters of the clustered GeoJSON source `source_id`
/// in `sources` (from the most recent render attempt), passing the cluster's direct
/// children.
fn query_cluster<T>(
    sources: Option<&mln_style::SourceList>,
    source_id: &str,
    cluster_id: u32,
    read: impl FnOnce(&dyn ClusterQueries, Features) -> Result<T, Error>,
) -> Result<T, Error> {
    const ZOOM_BITS: u32 = 0x1F;

    let source = sources
        .and_then(|sources| sources.get(source_id))
        .ok_or_else(|| Error::not_found(format!("the session's last render has no source named {source_id}")))?;
    let geojson = SourceData::<GeoJsonSourceType>::recover(source)
        .ok_or_else(|| Error::invalid_argument(format!("source {source_id} is not a GeoJSON source")))?;
    if !geojson.options.options.cluster {
        return Err(Error::invalid_argument(format!("GeoJSON source {source_id} does not cluster")));
    }
    let data = geojson.description::<Arc<dyn GeoJSONData>>().cloned();
    let clusters = data.as_deref().and_then(|data| data.clusters()).filter(|_| cluster_id & ZOOM_BITS != 0);
    let children =
        clusters.and_then(|clusters| clusters.children(cluster_id).ok()).filter(|children| !children.is_empty());
    match (clusters, children) {
        (Some(clusters), Some(children)) => read(clusters, children),
        _ => Err(Error::not_found(format!("the source has no cluster with ID {cluster_id}"))),
    }
}

/// Prepared build job for a GeoJSON source, suitable for running on a worker
/// thread and installing back onto the map via [`CoalescedGeoJson::finish`].
pub struct GeoJsonBuildJob {
    source_id: String,
    build_id: u64,
    load: u64,
    options: Arc<GeoJSONOptions>,
    world: WorldMapping,
    geojson: GeoJson,
}

/// Completed background GeoJSON build ready for [`CoalescedGeoJson::finish`].
pub struct GeoJsonBuilt {
    source_id: String,
    build_id: u64,
    load: u64,
    data: Result<Arc<dyn GeoJSONData>, Error>,
}

impl GeoJsonBuildJob {
    /// Builds the tiled/clustered GeoJSON data on any thread.
    #[must_use]
    pub fn build(self) -> GeoJsonBuilt {
        let data = create_geojson_data_in(self.geojson, &self.options, &self.world);
        GeoJsonBuilt { source_id: self.source_id, build_id: self.build_id, load: self.load, data }
    }
}

/// Outcome of submitting a GeoJSON update to [`CoalescedGeoJson`].
pub enum GeoJsonSubmission<C> {
    /// Source has synchronous tiling enabled: data was built and installed
    /// immediately, superseding any earlier in-flight or waiting builds for
    /// this source (`cancelled`).
    Installed { callback: C, cancelled: Vec<C> },
    /// A background build should be spawned on a thread pool, superseding any
    /// stale callbacks (`cancelled`) if the source was replaced under the same
    /// ID before [`CoalescedGeoJson::reconcile`] ran.
    Start { job: Box<GeoJsonBuildJob>, cancelled: Vec<C> },
    /// A build is already in flight; this data is now queued as the latest
    /// waiter. Contains any previously waiting callback that was superseded.
    Queued { superseded: Option<C> },
}

/// Outcome of completing a background build in [`CoalescedGeoJson::finish`].
pub struct GeoJsonFinished<C> {
    /// Callback of the finished build and whether installing it succeeded.
    pub finished: Option<(C, Result<(), Error>)>,
    /// Next coalesced build to spawn, if a waiting update was queued while this build ran.
    pub next: Option<Box<GeoJsonBuildJob>>,
    /// Waiting callback cancelled because the source left the style before it could start.
    pub cancelled_waiting: Option<C>,
}

struct GeoJsonEntry<C> {
    instance: SourceInstance,
    building: Option<(u64, C)>,
    waiting: Option<(GeoJson, C)>,
}

/// Latest-wins background GeoJSON tiling coordinator for one [`Map`].
///
/// While a source is building GeoJSON data on a background thread, only the
/// newest queued update waits behind it; older waiting updates are superseded.
/// Synchronous sources (`synchronousUpdate: true`) build and install inline,
/// superseding any earlier in-flight or waiting updates for the same source.
pub struct CoalescedGeoJson<C> {
    entries: HashMap<String, GeoJsonEntry<C>>,
    next_build_id: u64,
}

impl<C> GeoJsonEntry<C> {
    fn drain_callbacks(&mut self, out: &mut Vec<C>) {
        if let Some((_, cb)) = self.building.take() {
            out.push(cb);
        }
        if let Some((_, cb)) = self.waiting.take() {
            out.push(cb);
        }
    }
}

impl<C> Default for CoalescedGeoJson<C> {
    fn default() -> Self {
        Self { entries: HashMap::default(), next_build_id: 0 }
    }
}

impl<C> CoalescedGeoJson<C> {
    fn next_build_id(&mut self) -> u64 {
        let id = self.next_build_id;
        self.next_build_id = self.next_build_id.wrapping_add(1);
        id
    }

    /// Submits GeoJSON `input` (UTF-8 text, `mln_wire` JSON bytes, or a parsed
    /// [`mln_wire::json::Value`]) for `source_id`.
    ///
    /// Parses and validates the GeoJSON on the calling thread; returns `(error,
    /// callback)` on failure so the caller can deliver the error (`NotFound`
    /// when no such source exists, `InvalidState` when no style is loaded, or
    /// `InvalidArgument` when the source is not GeoJSON or `input` is invalid).
    pub fn submit<'a>(
        &mut self,
        map: &mut Map,
        source_id: &str,
        input: impl Into<mln_wire::json::JsonSlice<'a>>,
        callback: C,
    ) -> Result<GeoJsonSubmission<C>, (Error, C)> {
        let input = input.into();
        let prepared = (|| {
            require_loaded(map)?;
            let source = map
                .source(source_id)
                .ok_or_else(|| Error::not_found(format!("source \"{source_id}\" does not exist")))?;
            let data = SourceData::<GeoJsonSourceType>::recover(source)
                .ok_or_else(|| Error::invalid_argument(format!("source \"{source_id}\" is not a GeoJSON source")))?;
            let geojson = parse_geojson(input)?;
            if data.options.options.cluster {
                check_clusterable(&geojson, data.options.options.filter.is_some())?;
            }
            let instance = source.instance();
            let options = Arc::clone(&data.options.options);
            let world = map.transform_state().view().world().clone();
            Ok((instance, data.load, options, world, data.options.synchronous_update, geojson))
        })();
        let (instance, load, options, world, synchronous, geojson) = match prepared {
            Ok(prepared) => prepared,
            Err(error) => return Err((error, callback)),
        };
        if synchronous {
            return match create_geojson_data_in(geojson, &options, &world) {
                Ok(data) => match map.edit_style(|style| style.apply(set_data(source_id, Some(data)))) {
                    Ok(()) => {
                        let mut cancelled = Vec::new();
                        if let Some(mut existing) = self.entries.remove(source_id) {
                            existing.drain_callbacks(&mut cancelled);
                        }
                        Ok(GeoJsonSubmission::Installed { callback, cancelled })
                    }
                    Err(error) => Err((error, callback)),
                },
                Err(error) => Err((error, callback)),
            };
        }
        let mut stale_cancelled = Vec::new();
        if self.entries.get(source_id).is_some_and(|existing| existing.instance != instance)
            && let Some(mut stale) = self.entries.remove(source_id)
        {
            stale.drain_callbacks(&mut stale_cancelled);
        }
        let needs_start = self.entries.get(source_id).is_none_or(|existing| existing.building.is_none());
        if needs_start {
            let build_id = self.next_build_id();
            let entry = self.entries.entry(source_id.to_owned()).or_insert_with(|| GeoJsonEntry {
                instance,
                building: None,
                waiting: None,
            });
            entry.instance = instance;
            entry.building = Some((build_id, callback));
            Ok(GeoJsonSubmission::Start {
                job: Box::new(GeoJsonBuildJob {
                    source_id: source_id.to_owned(),
                    build_id,
                    load,
                    options,
                    world,
                    geojson,
                }),
                cancelled: stale_cancelled,
            })
        } else {
            let entry = self.entries.entry(source_id.to_owned()).or_insert_with(|| GeoJsonEntry {
                instance,
                building: None,
                waiting: None,
            });
            let superseded = entry.waiting.replace((geojson, callback)).map(|(_, cb)| cb);
            Ok(GeoJsonSubmission::Queued { superseded })
        }
    }

    /// Cancels any waiting update for `source_id` (for example after setting a URL).
    pub fn cancel_waiting(&mut self, source_id: &str) -> Option<C> {
        self.entries.get_mut(source_id).and_then(|entry| entry.waiting.take()).map(|(_, cb)| cb)
    }

    /// Cancels all in-flight/waiting updates for sources that left the style.
    pub fn reconcile(&mut self, map: &Map) -> Vec<C> {
        let mut cancelled = Vec::new();
        self.entries.retain(|id, entry| {
            if map.source(id).is_some_and(|found| found.instance() == entry.instance) {
                return true;
            }
            entry.drain_callbacks(&mut cancelled);
            false
        });
        cancelled
    }

    /// Cancels and returns every tracked callback (for example on map release).
    pub fn drain_all(&mut self) -> Vec<C> {
        let mut cancelled = Vec::new();
        for (_, mut entry) in self.entries.drain() {
            entry.drain_callbacks(&mut cancelled);
        }
        cancelled
    }

    /// Installs the result of a completed background build, returning its
    /// callback outcome plus any next coalesced build to spawn.
    pub fn finish(&mut self, map: &mut Map, built: GeoJsonBuilt) -> GeoJsonFinished<C> {
        let GeoJsonBuilt { source_id, build_id, load, data } = built;
        let Some(entry) = self.entries.get_mut(&source_id) else {
            return GeoJsonFinished { finished: None, next: None, cancelled_waiting: None };
        };
        let Some((_, callback)) = entry.building.take_if(|(id, _)| *id == build_id) else {
            return GeoJsonFinished { finished: None, next: None, cancelled_waiting: None };
        };
        let instance = entry.instance;
        let current_load = map
            .source(&source_id)
            .filter(|source| source.instance() == instance)
            .and_then(SourceData::<GeoJsonSourceType>::recover)
            .map(|source_data| source_data.load);
        let installed = match data {
            Err(error) => Err(error),
            Ok(_) if current_load != Some(load) => {
                Err(Error::cancelled("the source's data was replaced before this data was ready"))
            }
            Ok(data) => map.edit_style(|style| style.apply(set_data(&source_id, Some(data)))),
        };
        let current_for_next = map
            .source(&source_id)
            .filter(|source| source.instance() == instance)
            .and_then(SourceData::<GeoJsonSourceType>::recover)
            .map(|source_data| {
                (
                    Arc::clone(&source_data.options.options),
                    map.transform_state().view().world().clone(),
                    source_data.load,
                )
            });
        let waiting = self.entries.get_mut(&source_id).and_then(|entry| entry.waiting.take());
        let (next, cancelled_waiting) = match (waiting, current_for_next) {
            (Some((geojson, next_cb)), Some((options, world, next_load))) => {
                let next_id = self.next_build_id();
                if let Some(entry) = self.entries.get_mut(&source_id) {
                    entry.building = Some((next_id, next_cb));
                }
                (
                    Some(Box::new(GeoJsonBuildJob {
                        source_id,
                        build_id: next_id,
                        load: next_load,
                        options,
                        world,
                        geojson,
                    })),
                    None,
                )
            }
            (Some((_, next_cb)), None) => {
                self.entries.remove(&source_id);
                (None, Some(next_cb))
            }
            (None, _) => {
                self.entries.remove(&source_id);
                (None, None)
            }
        };
        GeoJsonFinished { finished: Some((callback, installed)), next, cancelled_waiting }
    }
}

impl BuiltinSourcesExt for Map {
    fn cluster_children(&self, source_id: &str, cluster_id: u32) -> Result<Features, Error> {
        cluster_children(self.rendered_sources()?, source_id, cluster_id)
    }

    fn cluster_leaves(&self, source_id: &str, cluster_id: u32, page: Page) -> Result<Features, Error> {
        cluster_leaves(self.rendered_sources()?, source_id, cluster_id, page)
    }

    fn cluster_expansion_zoom(&self, source_id: &str, cluster_id: u32) -> Result<u8, Error> {
        cluster_expansion_zoom(self.rendered_sources()?, source_id, cluster_id)
    }

    fn add_geojson_source(&mut self, id: &str, data: GeoJson, options: &GeoJsonSourceOptions) -> Result<(), Error> {
        require_new_source(self, id)?;
        let functions = Arc::clone(self.style().registry().functions());
        let core_options = Arc::new(options.to_core(&functions)?);
        if core_options.cluster {
            check_clusterable(&data, core_options.filter.is_some())?;
        }
        let world = self.transform_state().view().world().clone();
        let tiled = create_geojson_data_in(data, &core_options, &world)?;
        let source_data = SourceData::<GeoJsonSourceType>::with_description(
            StyleGeoJsonSourceOptions::new(core_options),
            Arc::new(tiled),
        );
        self.add_source(Source::new(id, source_data))
    }

    fn set_geojson_source_data(&mut self, id: &str, data: GeoJson) -> Result<(), Error> {
        require_loaded(self)?;
        let source = self.source(id).ok_or_else(|| Error::not_found(format!("source \"{id}\" does not exist")))?;
        let source_data = SourceData::<GeoJsonSourceType>::recover(source)
            .ok_or_else(|| Error::invalid_argument(format!("source \"{id}\" is not a GeoJSON source")))?;
        let core_options = Arc::clone(&source_data.options.options);
        if core_options.cluster {
            check_clusterable(&data, core_options.filter.is_some())?;
        }
        let world = self.transform_state().view().world().clone();
        let tiled = create_geojson_data_in(data, &core_options, &world)?;
        self.edit_style(|style| style.apply(set_data(id, Some(tiled))))
    }

    fn add_image_source(&mut self, id: &str, image: PremultipliedImage, coordinates: [LatLng; 4]) -> Result<(), Error> {
        require_new_source(self, id)?;
        let options = ImageSourceOptions { url: None, coordinates };
        let source_data = SourceData::<ImageSourceType>::with_description(options, Arc::new(image));
        self.add_source(Source::new(id, source_data))
    }

    fn set_image_source(&mut self, id: &str, image: PremultipliedImage) -> Result<(), Error> {
        require_loaded(self)?;
        self.edit_style(|style| style.apply(set_image(id, image)))
    }

    fn set_style_source_options(&mut self, id: &str, options: SourceOptions) -> Result<(), Error> {
        require_loaded(self)?;
        let source = self.source(id).ok_or_else(|| Error::not_found(format!("source \"{id}\" does not exist")))?;
        let mut common = *source.common();
        if options.synchronous_tiling.is_some() && SourceData::<GeoJsonSourceType>::recover(source).is_none() {
            return Err(Error::invalid_argument(format!("source \"{id}\" is not a GeoJSON source")));
        }
        self.edit_style(|style| {
            if let Some(volatile) = options.volatile {
                common.volatile = volatile;
                style.apply(Edit::SetSourceCommon { id: id.to_owned(), common })?;
            }
            match options.synchronous_tiling {
                Some(enabled) => style.apply(GeoJsonSourceType::set_synchronous(id.to_owned(), enabled)),
                None => Ok(()),
            }
        })
    }

    fn set_geojson_source_url(&mut self, id: &str, url: impl Into<String>) -> Result<(), Error> {
        require_loaded(self)?;
        self.edit_style(|style| style.apply(GeoJsonSourceType::set_url(id.to_owned(), url.into())))
    }

    fn update_image_source(
        &mut self,
        id: &str,
        coordinates: Option<[LatLng; 4]>,
        content: Option<ImageSourceContent>,
    ) -> Result<(), Error> {
        require_loaded(self)?;
        let source = self.source(id).ok_or_else(|| Error::not_found(format!("source \"{id}\" does not exist")))?;
        if SourceData::<ImageSourceType>::recover(source).is_none() {
            return Err(Error::invalid_argument(format!("source \"{id}\" is not an image source")));
        }
        self.edit_style(|style| {
            if let Some(coordinates) = coordinates {
                style.apply(ImageSourceType::set_coordinates(id.to_owned(), coordinates))?;
            }
            match content {
                Some(ImageSourceContent::Url(url)) => style.apply(ImageSourceType::set_url(id.to_owned(), url)),
                Some(ImageSourceContent::Image(image)) => style.apply(set_image(id.to_owned(), image)),
                None => Ok(()),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use mln_engine::{Context, ContextOptions, MapOptions};
    use mln_style::error::ErrorKind;
    use mln_style::tile_id::CanonicalTileID;

    use super::*;
    use crate::sources::geojson::geojson_data;

    const EMPTY_STYLE: &str = r#"{"version":8,"sources":{},"layers":[]}"#;
    const POINT_A: &str = r#"{"type":"FeatureCollection","features":[{"type":"Feature","geometry":{"type":"Point","coordinates":[0.0,0.0]},"properties":{"name":"a"}}]}"#;
    const POINT_B: &str = r#"{"type":"FeatureCollection","features":[{"type":"Feature","geometry":{"type":"Point","coordinates":[10.0,10.0]},"properties":{"name":"b"}}]}"#;

    const LINE: &str = r#"{"type":"FeatureCollection","features":[{"type":"Feature","geometry":{"type":"LineString","coordinates":[[0,0],[1,1]]},"properties":{}}]}"#;

    /// Clustering takes a feature collection of points, or of anything a
    /// filter may drop, and names what it refuses.
    #[rstest::rstest]
    #[case::points(POINT_A, false, None)]
    #[case::an_empty_collection(r#"{"type":"FeatureCollection","features":[]}"#, false, None)]
    #[case::a_line_that_a_filter_may_drop(LINE, true, None)]
    #[case::a_line(LINE, false, Some("feature 0 has LineString geometry"))]
    #[case::a_bare_geometry(r#"{"type":"Point","coordinates":[0,0]}"#, false, Some("the data is a bare geometry"))]
    #[case::a_single_feature(
        r#"{"type":"Feature","geometry":{"type":"Point","coordinates":[0,0]},"properties":{}}"#,
        false,
        Some("the data is a single feature")
    )]
    fn clustering_takes_a_collection_of_points(
        #[case] json: &str,
        #[case] filtered: bool,
        #[case] refused: Option<&str>,
    ) {
        let result = check_clusterable(&parse_geojson(json).unwrap(), filtered);
        match refused {
            None => result.unwrap(),
            Some(reason) => {
                let error = result.unwrap_err();
                assert_eq!(error.kind(), ErrorKind::InvalidArgument);
                assert!(error.message().contains(reason), "{}", error.message());
            }
        }
    }

    #[test]
    fn parse_geojson_parses_valid_and_rejects_invalid() {
        let parsed = parse_geojson(POINT_A).expect("valid GeoJSON");
        assert!(matches!(parsed, GeoJson::FeatureCollection { .. }));

        let bad_json = parse_geojson("{not json").expect_err("invalid JSON fails");
        assert_eq!(bad_json.kind(), ErrorKind::InvalidArgument);
        assert!(bad_json.to_string().contains("not valid JSON"));

        let bad_geojson = parse_geojson(r#"{"type":"Unknown"}"#).expect_err("invalid GeoJSON fails");
        assert_eq!(bad_geojson.kind(), ErrorKind::InvalidArgument);
        assert!(bad_geojson.to_string().contains("invalid"));
    }

    #[test]
    fn geojson_source_options_preserve_the_height_reference() {
        let registry = crate::registry();
        for height_mode in [None, Some(HeightMode::Absolute), Some(HeightMode::Ground)] {
            let options = GeoJsonSourceOptions { height_mode, ..Default::default() };
            let core = options.to_core(registry.functions()).unwrap();
            assert_eq!(core.height_mode, height_mode);
            assert_eq!(GeoJsonSourceOptions::from_core(&core), options);
        }
    }

    #[test]
    fn add_and_update_geojson_source_on_map() {
        let ctx = Context::with_registry(&ContextOptions::default(), crate::registry()).expect("context");
        let mut map = ctx.create_map(MapOptions::default()).expect("map");

        let before_style = map
            .add_geojson_source("points", parse_geojson(POINT_A).expect("GeoJSON"), &GeoJsonSourceOptions::default())
            .expect_err("style must be loaded");
        assert_eq!(before_style.kind(), ErrorKind::InvalidState);

        map.set_style_json(EMPTY_STYLE).expect("empty style");
        map.add_geojson_source("points", parse_geojson(POINT_A).expect("GeoJSON"), &GeoJsonSourceOptions::default())
            .expect("add GeoJSON source");

        let source = map.source("points").expect("source exists");
        let first = geojson_data(source).expect("GeoJSON data attached");
        let tile = first.tile(&CanonicalTileID::new(0, 0, 0));
        assert_eq!(tile.len(), 1);
        assert_eq!(tile[0].properties.get("name"), Some(&mln_style::feature::Value::String("a".to_owned())));

        let duplicate = map
            .add_geojson_source("points", parse_geojson(POINT_A).expect("GeoJSON"), &GeoJsonSourceOptions::default())
            .expect_err("duplicate source fails");
        assert_eq!(duplicate.kind(), ErrorKind::AlreadyExists);

        map.set_geojson_source_data("points", parse_geojson(POINT_B).expect("GeoJSON")).expect("update GeoJSON source");
        let source = map.source("points").expect("source exists");
        let updated = geojson_data(source).expect("updated GeoJSON data");
        let tile = updated.tile(&CanonicalTileID::new(0, 0, 0));
        assert_eq!(tile.len(), 1);
        assert_eq!(tile[0].properties.get("name"), Some(&mln_style::feature::Value::String("b".to_owned())));

        let missing = map
            .set_geojson_source_data("missing", parse_geojson(POINT_B).expect("GeoJSON"))
            .expect_err("missing source fails");
        assert_eq!(missing.kind(), ErrorKind::NotFound);

        let bad_options = GeoJsonSourceOptions { max_zoom: 25, ..GeoJsonSourceOptions::default() };
        let invalid = map
            .add_geojson_source("bad", parse_geojson(POINT_A).expect("GeoJSON"), &bad_options)
            .expect_err("out-of-range options fail");
        assert_eq!(invalid.kind(), ErrorKind::InvalidArgument);
    }

    #[test]
    fn add_and_update_image_source_on_map() {
        let ctx = Context::with_registry(&ContextOptions::default(), crate::registry()).expect("context");
        let mut map = ctx.create_map(MapOptions::default()).expect("map");
        map.set_style_json(EMPTY_STYLE).expect("empty style");

        let coords = [
            LatLng::new(1.0, 0.0).expect("latlng"),
            LatLng::new(1.0, 1.0).expect("latlng"),
            LatLng::new(0.0, 1.0).expect("latlng"),
            LatLng::new(0.0, 0.0).expect("latlng"),
        ];
        let red = PremultipliedImage::from_vec(mln_style::size::Size::new(1, 1), vec![255, 0, 0, 255]);
        let blue = PremultipliedImage::from_vec(mln_style::size::Size::new(1, 1), vec![0, 0, 255, 255]);

        map.add_image_source("overlay", red, coords).expect("add image source");
        let source = map.source("overlay").expect("source exists");
        let data = SourceData::<ImageSourceType>::recover(source).expect("image source");
        assert_eq!(data.options.coordinates, coords);
        assert_eq!(
            data.description::<PremultipliedImage>().map(|img| img.data.as_slice()),
            Some(&[255, 0, 0, 255][..])
        );

        map.set_image_source("overlay", blue).expect("update image source");
        let source = map.source("overlay").expect("source exists");
        let data = SourceData::<ImageSourceType>::recover(source).expect("image source");
        assert_eq!(
            data.description::<PremultipliedImage>().map(|img| img.data.as_slice()),
            Some(&[0, 0, 255, 255][..])
        );
    }

    #[test]
    fn coalesced_geojson_latest_wins_and_sync_supersedes_inflight() {
        let ctx = Context::with_registry(&ContextOptions::default(), crate::registry()).expect("context");
        let mut map = ctx.create_map(MapOptions::default()).expect("map");
        map.set_style_json(EMPTY_STYLE).expect("empty style");
        map.add_geojson_source("pts", parse_geojson(POINT_A).expect("GeoJSON"), &GeoJsonSourceOptions::default())
            .expect("add GeoJSON source");

        let mut coalesced = CoalescedGeoJson::<u32>::default();
        let GeoJsonSubmission::Start { job: job1, cancelled } =
            coalesced.submit(&mut map, "pts", POINT_A, 1).expect("submit 1")
        else {
            panic!("first submit must start a build");
        };
        assert_eq!(cancelled, Vec::<u32>::new());

        let GeoJsonSubmission::Queued { superseded } = coalesced.submit(&mut map, "pts", POINT_B, 2).expect("submit 2")
        else {
            panic!("second submit must queue behind in-flight build");
        };
        assert_eq!(superseded, None);

        let GeoJsonSubmission::Queued { superseded } = coalesced.submit(&mut map, "pts", POINT_A, 3).expect("submit 3")
        else {
            panic!("third submit must supersede waiting build");
        };
        assert_eq!(superseded, Some(2));

        // Flip synchronous tiling on and submit 4: it must install immediately
        // and cancel both the in-flight build (1) and the waiting build (3).
        map.set_style_source_options(
            "pts",
            SourceOptions { synchronous_tiling: Some(true), ..SourceOptions::default() },
        )
        .expect("enable synchronous tiling");
        let GeoJsonSubmission::Installed { callback, cancelled } =
            coalesced.submit(&mut map, "pts", POINT_B, 4).expect("sync submit 4")
        else {
            panic!("synchronous submit must install immediately");
        };
        assert_eq!(callback, 4);
        assert_eq!(cancelled, vec![1, 3]);

        // Finishing the stale build 1 must neither overwrite 4 nor start 3.
        let built1 = job1.build();
        let finished = coalesced.finish(&mut map, built1);
        assert!(finished.finished.is_none());
        assert!(finished.next.is_none());
        assert!(finished.cancelled_waiting.is_none());

        let data = geojson_data(map.source("pts").expect("source exists")).expect("GeoJSON data");
        let tile = data.tile(&CanonicalTileID::new(0, 0, 0));
        assert_eq!(tile[0].properties.get("name"), Some(&mln_style::feature::Value::String("b".to_owned())));
    }
}
