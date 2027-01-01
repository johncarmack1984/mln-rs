pub(crate) mod feature_index;
mod geometry;

pub use feature_index::{FeatureIndex, IndexedSubfeature, translate_query_geometry};
pub use geometry::RenderedQueryGeometry;
use mln_style::filter::Filter;

/// Options for query rendered features.
#[derive(Clone, Debug, Default)]
pub struct RenderedQueryOptions {
    /// The ids of the layers to include in the query.
    pub layer_ids: Option<Vec<String>>,

    pub filter: Option<Filter>,
}

impl RenderedQueryOptions {
    #[must_use]
    pub fn new(layer_ids: Option<Vec<String>>, filter: Option<Filter>) -> Self {
        RenderedQueryOptions { layer_ids, filter }
    }
}

/// Options for query source features
#[derive(Clone, Debug, Default)]
pub struct SourceQueryOptions {
    /// Required for a vector source, ignored for a GeoJSON source
    pub(crate) source_layers: Option<Vec<String>>,

    pub(crate) filter: Option<Filter>,
}

impl SourceQueryOptions {
    #[must_use]
    pub fn new(source_layers: Option<Vec<String>>, filter: Option<Filter>) -> Self {
        SourceQueryOptions { source_layers, filter }
    }
}
