//! Tile-layout feature transforms (`FeatureTransform`), allowing plugins to
//! modify or drop features of other layers (including built-in layers) while
//! their tiles are built.

use std::borrow::Cow;

use crate::backend::{FeatureTransformBuilderBackend, FeatureTransformCxBackend, TransformPlanBackend};
use crate::error::Result;
use crate::extension::StyleView;
use crate::types::{FeatureId, FeatureType, PointI16, TileId};

/// How a [`FeatureTransform`] behaves when its auxiliary source yields no
/// matching features for a tile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EmptyAux {
    /// Leave the target layer untouched without invoking
    /// [`FeatureTransform::transform`].
    #[default]
    PassThrough,
    /// Invoke [`FeatureTransform::transform`] even when the auxiliary tile has
    /// zero matching features (for example, an intersection / keep-inside mask).
    Run,
}

/// Optional auxiliary geometry input for a feature transform attachment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TransformAux<'a> {
    /// No auxiliary source; transforms the target layer's features on their own.
    #[default]
    None,
    /// Reads features from the named style layer's `source`, `source-layer`,
    /// `filter`, and `[minzoom, maxzoom]` range.
    Layer(&'a str),
    /// Reads features directly from `(source, source_layer)` without a filter.
    Source { source: &'a str, source_layer: &'a str },
}

/// Collector passed to [`FeatureTransform::plan`] for attaching transforms to
/// target layers in a style.
pub struct TransformPlan<'a> {
    backend: &'a mut dyn TransformPlanBackend,
}

impl<'a> TransformPlan<'a> {
    #[doc(hidden)]
    #[must_use]
    pub fn from_backend(backend: &'a mut dyn TransformPlanBackend) -> Self {
        Self { backend }
    }

    /// Attaches this transform to `target_layer`, optionally fed by `aux`, with
    /// opaque `config` bytes serialized to tile workers.
    pub fn attach(
        &mut self,
        target_layer: &str,
        aux: TransformAux<'_>,
        config: &[u8],
        empty_aux: EmptyAux,
    ) -> Result<()> {
        self.backend.attach(target_layer, aux, config, empty_aux)
    }
}

/// Metadata and bounding box for a loaded feature inside [`FeatureTransformCx`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransformFeatureInfo {
    pub feature_index: usize,
    pub feature_type: FeatureType,
    pub ring_count: usize,
    pub id: Option<FeatureId>,
    /// Axis-aligned bounding box `[min_x, min_y, max_x, max_y]` in tile units,
    /// or `None` when the feature has no vertices.
    pub bounds: Option<[i16; 4]>,
}

/// Tile-worker read context passed to [`FeatureTransform::transform`].
pub struct FeatureTransformCx<'a> {
    backend: &'a mut dyn FeatureTransformCxBackend,
}

impl<'a> FeatureTransformCx<'a> {
    #[doc(hidden)]
    #[must_use]
    pub fn from_backend(backend: &'a mut dyn FeatureTransformCxBackend) -> Self {
        Self { backend }
    }

    /// Tile being laid out.
    #[must_use]
    pub fn tile_id(&self) -> TileId {
        self.backend.tile_id()
    }

    /// Layout zoom level (`tile_id().overscaled_z as f64`).
    #[must_use]
    pub fn zoom(&self) -> f64 {
        self.backend.zoom()
    }

    /// Opaque configuration bytes supplied by [`TransformPlan::attach`].
    #[must_use]
    pub fn config(&self) -> &[u8] {
        self.backend.config()
    }

    /// Number of target features available to inspect.
    #[must_use]
    pub fn feature_count(&self) -> usize {
        self.backend.feature_count()
    }

    /// Loads target feature `index` (0..[`Self::feature_count`]) as the active
    /// target feature for [`Self::feature_ring`].
    pub fn load_feature(&mut self, index: usize) -> Result<TransformFeatureInfo> {
        self.backend.load_feature(index)
    }

    /// Ring `ring_index` of the currently loaded target feature.
    #[must_use]
    pub fn feature_ring(&self, ring_index: usize) -> Option<Cow<'_, [PointI16]>> {
        self.backend.feature_ring(ring_index)
    }

    /// Number of auxiliary features available for this tile (0 when no
    /// auxiliary source was attached or none matched).
    #[must_use]
    pub fn aux_feature_count(&self) -> usize {
        self.backend.aux_feature_count()
    }

    /// Loads auxiliary feature `index` (0..[`Self::aux_feature_count`]) as the
    /// active auxiliary feature for [`Self::aux_feature_ring`].
    pub fn load_aux_feature(&mut self, index: usize) -> Result<TransformFeatureInfo> {
        self.backend.load_aux_feature(index)
    }

    /// Ring `ring_index` of the currently loaded auxiliary feature.
    #[must_use]
    pub fn aux_feature_ring(&self, ring_index: usize) -> Option<Cow<'_, [PointI16]>> {
        self.backend.aux_feature_ring(ring_index)
    }
}

/// Sparse edit collector passed to [`FeatureTransform::transform`].
///
/// Any target feature index that is neither dropped nor replaced passes through
/// unchanged with zero copying.
pub struct FeatureTransformBuilder<'a> {
    backend: &'a mut dyn FeatureTransformBuilderBackend,
}

impl<'a> FeatureTransformBuilder<'a> {
    #[doc(hidden)]
    #[must_use]
    pub fn from_backend(backend: &'a mut dyn FeatureTransformBuilderBackend) -> Self {
        Self { backend }
    }

    /// Removes target feature `index` (0..[`FeatureTransformCx::feature_count`]).
    pub fn drop_feature(&mut self, index: usize) -> Result<()> {
        self.backend.drop_feature(index)
    }

    /// Replaces the geometry of target feature `index` with `rings` of
    /// `feature_type`. Passing empty `rings` drops the feature.
    pub fn replace_geometry(&mut self, index: usize, feature_type: FeatureType, rings: &[&[PointI16]]) -> Result<()> {
        self.backend.replace_geometry(index, feature_type, rings)
    }
}

/// Transforms features of other layers (built-in or plugin) during tile layout.
///
/// Register via [`crate::PluginRegistrar::add_feature_transform_plugin`].
pub trait FeatureTransform: Send + Sync + 'static {
    /// Unique transform identifier (for example `"org.maplibre.mlnrs.plugin.clip"`), used to
    /// dispatch worker jobs across threads, Web Workers, and the C Plugin ABI.
    fn name(&self) -> &str;

    /// Inspects `style` on the render thread and attaches transforms to target
    /// layers on `plan`.
    fn plan(&self, style: &StyleView<'_>, plan: &mut TransformPlan<'_>);

    /// Runs on a tile worker to transform a target layer's features for one tile.
    fn transform(&self, cx: &mut FeatureTransformCx<'_>, out: &mut FeatureTransformBuilder<'_>) -> Result<()>;
}
