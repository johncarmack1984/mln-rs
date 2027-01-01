//! GeoJSON sources: features from GeoJSON data that the style or the API
//! gives, or that the source's URL points to, cut into tiles or clustered.
//!
//! The data is tiled and clustered in the world square of the map that
//! draws the source, Mercator's or a registered projection's; it stays
//! lng/lat to the app. When the style's projection changes, the map tiles a
//! source's data again in the new one from its URL's GeoJSON or the
//! style's. A source keeps no GeoJSON set on it, in any projection.

mod reproject;

use std::sync::{Arc, OnceLock};

pub use reproject::features_to_world;

use crate::collections::VecMap;
use crate::conversion::{Convertible, Error as ConversionError};
use crate::expression::{EvaluationContext, Expr, Functions, with_geojson_feature};
use crate::feature::geojson::GeoJson;
use crate::feature::{Feature, Heights, Identifier};
use crate::filter::Filter;
use crate::layer::SourceKind;
use crate::range::Range;
use crate::source::{JsonObject, Source, SourceData, SourceTypeInfo, StyleSourceType};
use crate::types::HeightMode;
use crate::{Edit, constants};

/// A `clusterProperties` member: its map expression, then its reduce
/// expression.
pub type ClusterExpression = (Arc<Expr>, Arc<Expr>);
pub type ClusterProperties = VecMap<String, ClusterExpression>;

#[derive(Clone)]
pub struct GeoJSONOptions {
    // GeoJSON-VT options
    pub minzoom: u8,
    pub maxzoom: u8,
    pub tile_size: u16,
    pub buffer: u16,
    pub tolerance: f64,
    pub line_metrics: bool,
    /// How line layers interpret Z coordinates in meters. With `None`
    /// (the default), all positions draw in 2D. A missing Z counts as zero.
    /// Absolute Z is an altitude. Ground Z is added to the exaggerated
    /// terrain elevation. Terrain exaggeration never scales Z itself.
    pub height_mode: Option<HeightMode>,

    // Clustering options
    pub cluster: bool,
    pub cluster_radius: u16,
    pub cluster_max_zoom: u8,
    pub cluster_min_points: usize,
    pub cluster_properties: ClusterProperties,

    // Feature ids
    /// Whether each feature's id is its index in the data, in place of the
    /// id it has.
    pub generate_id: bool,
    /// The property whose value is each feature's id, in place of the id it
    /// has or [`generate_id`](Self::generate_id) gives it. A feature without
    /// the property has no id.
    pub promote_id: Option<String>,

    /// The filter a feature must pass, evaluated at zoom 0, to be tiled or
    /// clustered, and to take an index under
    /// [`generate_id`](Self::generate_id).
    pub filter: Option<Filter>,

    // Update options
    pub synchronous_update: bool,

    /// The style's attribution for the source, reported by
    /// `Source::get_attribution`.
    pub attribution: Option<String>,
}

impl Default for GeoJSONOptions {
    fn default() -> Self {
        GeoJSONOptions {
            minzoom: 0,
            maxzoom: 18,
            tile_size: constants::TILE_SIZE_I,
            buffer: 128,
            tolerance: 0.375,
            line_metrics: false,
            height_mode: None,
            cluster: false,
            cluster_radius: 50,
            cluster_max_zoom: 17,
            cluster_min_points: 2,
            cluster_properties: ClusterProperties::new(),
            generate_id: false,
            promote_id: None,
            filter: None,
            synchronous_update: false,
            attribution: None,
        }
    }
}

impl std::fmt::Debug for GeoJSONOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeoJSONOptions")
            .field("minzoom", &self.minzoom)
            .field("maxzoom", &self.maxzoom)
            .field("tile_size", &self.tile_size)
            .field("buffer", &self.buffer)
            .field("tolerance", &self.tolerance)
            .field("line_metrics", &self.line_metrics)
            .field("height_mode", &self.height_mode)
            .field("cluster", &self.cluster)
            .field("cluster_radius", &self.cluster_radius)
            .field("cluster_max_zoom", &self.cluster_max_zoom)
            .field("cluster_min_points", &self.cluster_min_points)
            .field("cluster_properties", &self.cluster_properties.keys().collect::<Vec<_>>())
            .field("generate_id", &self.generate_id)
            .field("promote_id", &self.promote_id)
            .field("filter", &self.filter.as_ref().map(Filter::serialize))
            .field("synchronous_update", &self.synchronous_update)
            .field("attribution", &self.attribution)
            .finish()
    }
}

impl GeoJSONOptions {
    /// The default options, as one shared instance.
    pub fn default_options() -> Arc<GeoJSONOptions> {
        static OPTIONS: OnceLock<Arc<GeoJSONOptions>> = OnceLock::new();
        Arc::clone(OPTIONS.get_or_init(|| Arc::new(GeoJSONOptions::default())))
    }
}

/// A source's filtered features in input order. When a height mode is set,
/// each feature has one height per position, including ring closures.
pub struct SourceFeatures {
    features: Vec<Feature>,
    heights: Option<Vec<Heights>>,
}

impl SourceFeatures {
    /// Filters in lng/lat, before generating or promoting ids. Missing or
    /// unrepresentable heights count as zero meters.
    #[must_use]
    pub fn new(data: GeoJson, options: &GeoJSONOptions) -> Self {
        let mode = options.height_mode;
        let count = data.feature_count();
        let mut features = Vec::with_capacity(count);
        let mut heights = mode.map(|_| Vec::with_capacity(count));
        data.for_each_feature(mode.is_some(), |mut feature, meters| {
            if let Some(filter) = &options.filter
                && !with_geojson_feature(&feature, EvaluationContext::new(0.0), |cx| filter.evaluate(cx))
            {
                return;
            }
            if let Some(property) = &options.promote_id {
                feature.id = Identifier::promoted(feature.properties.get(property));
            } else if options.generate_id {
                feature.id = Identifier::Uint(features.len() as u64);
            }
            features.push(feature);
            if let (Some(heights), Some(mode)) = (&mut heights, mode) {
                heights.push(Heights { mode, meters });
            }
        });
        Self { features, heights }
    }

    #[must_use]
    pub fn features(&self) -> &[Feature] {
        &self.features
    }

    /// The heights in feature order, absent on a two-dimensional source.
    #[must_use]
    pub fn heights(&self) -> Option<&[Heights]> {
        self.heights.as_deref()
    }

    /// The features without heights, as used for point clustering.
    #[must_use]
    pub fn into_features(self) -> Vec<Feature> {
        self.features
    }

    /// The features and their optional heights, consuming the collection so
    /// callers can move property maps and drop input geometries as they convert.
    #[must_use]
    pub fn into_parts(self) -> (Vec<Feature>, Option<Vec<Heights>>) {
        (self.features, self.heights)
    }
}

/// The GeoJSON source type.
pub struct GeoJsonSourceType;

/// GeoJSON that the style gives as a source's `data`, or why it isn't
/// GeoJSON, which fails the source as it loads rather than the style.
pub type InlineGeoJson = Arc<Result<GeoJson, String>>;

/// Where a GeoJSON source gets its data.
#[derive(Clone, Debug)]
pub enum GeoJsonInput {
    /// A URL to load the GeoJSON from.
    Url(String),
    /// GeoJSON written directly in the style.
    Inline(InlineGeoJson),
}

/// A GeoJSON source's options.
#[derive(Clone, Debug)]
pub struct GeoJsonSourceOptions {
    pub options: Arc<GeoJSONOptions>,
    /// `None` if the source is empty, or if the app set its data directly.
    pub input: Option<GeoJsonInput>,
    /// `options.synchronous_update` until the source's override replaces it.
    pub synchronous_update: bool,
}

impl GeoJsonSourceOptions {
    #[must_use]
    pub fn new(options: Arc<GeoJSONOptions>) -> Self {
        let synchronous_update = options.synchronous_update;
        GeoJsonSourceOptions { options, input: None, synchronous_update }
    }

    /// Whether the source has GeoJSON to tile again when the style's
    /// projection changes: a URL to request it from, or the style's.
    #[must_use]
    pub fn tiles_again(&self) -> bool {
        self.input.is_some()
    }

    #[must_use]
    pub fn zoom_range(&self) -> Range<u8> {
        Range::new(self.options.minzoom, self.options.maxzoom)
    }
}

impl StyleSourceType for GeoJsonSourceType {
    const INFO: SourceTypeInfo = SourceTypeInfo::borrowed("geojson", SourceKind::Geometry, true);

    type Options = GeoJsonSourceOptions;

    fn from_json(
        value: &Convertible<'_>,
        functions: &Arc<Functions>,
        error: &mut ConversionError,
    ) -> Option<SourceData<Self>> {
        crate::conversion::source::convert_geojson_source(value, functions, error)
    }

    /// Writes every option, and as `data` the source's URL. A source without
    /// a URL has no `data`, whether its GeoJSON came from its style JSON or
    /// the API, so that reading a source never copies its GeoJSON; adding
    /// the object back makes an empty source.
    fn serialize(source: &GeoJsonSourceOptions, out: &mut JsonObject) {
        let mut put = |name: &str, value: mln_wire::json::Value| {
            out.insert(name.to_owned(), value);
        };
        if let Some(GeoJsonInput::Url(url)) = &source.input {
            put("data", url.as_str().into());
        }
        let options = &source.options;
        put("minzoom", options.minzoom.into());
        put("maxzoom", options.maxzoom.into());
        put("buffer", options.buffer.into());
        put("tolerance", options.tolerance.into());
        put("lineMetrics", options.line_metrics.into());
        if let Some(mode) = options.height_mode {
            put("heightMode", mode.as_str().into());
        }
        put("cluster", options.cluster.into());
        put("clusterRadius", options.cluster_radius.into());
        put("clusterMaxZoom", options.cluster_max_zoom.into());
        put("clusterMinPoints", options.cluster_min_points.into());
        if !options.cluster_properties.is_empty() {
            let properties: JsonObject = options
                .cluster_properties
                .iter()
                .map(|(name, (map, reduce))| {
                    let pair = crate::feature::Value::Array(vec![reduce.serialize(), map.serialize()]);
                    (name.clone(), crate::conversion::value_to_json(&pair))
                })
                .collect();
            put("clusterProperties", properties.into());
        }
        put("generateId", options.generate_id.into());
        if let Some(property) = &options.promote_id {
            put("promoteId", property.as_str().into());
        }
        if let Some(filter) = &options.filter {
            put("filter", crate::conversion::value_to_json(&filter.serialize()));
        }
        put("synchronousUpdate", source.synchronous_update.into());
        if let Some(attribution) = &options.attribution {
            put("attribution", attribution.as_str().into());
        }
    }
}

impl GeoJsonSourceType {
    /// The edit that makes the GeoJSON source `id` load its data from
    /// `url`. Its data stays until the URL's arrives.
    pub fn set_url(id: impl Into<String>, url: impl Into<String>) -> Edit {
        let url = url.into();
        Edit::update_source::<Self>(id, "a GeoJSON source", |data| {
            data.options.input = Some(GeoJsonInput::Url(url));
            data.load += 1;
            true
        })
    }

    /// The edit that sets whether the tiles of the GeoJSON source `id` lay
    /// out in the call that asks for them, in place of its
    /// `synchronous_update` option.
    pub fn set_synchronous(id: impl Into<String>, synchronous: bool) -> Edit {
        Edit::update_source::<Self>(id, "a GeoJSON source", move |data| {
            let changed = data.options.synchronous_update != synchronous;
            data.options.synchronous_update = synchronous;
            changed
        })
    }
}

/// A GeoJSON source with `options` and no data until it gets some or a URL.
#[must_use]
pub fn geojson_source(id: &str, options: Arc<GeoJSONOptions>) -> Source {
    Source::new(id, SourceData::<GeoJsonSourceType>::new(GeoJsonSourceOptions::new(options)))
}

#[cfg(test)]
#[path = "geojson_test.rs"]
mod tests;
