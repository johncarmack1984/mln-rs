// A pattern layout lays out the features of a layer type whose spec
// (`PatternLayoutSpec`) says how it reads patterns and sort keys; the fill
// and line specs are below. A layout that sorts its features by key, which
// the spec's `sorted` asks for, sorts them once it has accepted them all.
//
// A `TileLayer` borrows its tile data, so the layout keeps feature indices
// and gets the features when it builds the bucket.

use std::sync::Arc;

use mln_engine::image::ImageType;
use mln_engine::layer::binders::{PatternDependency, PatternLayerMap};
use mln_engine::layer::{Bucket, BuildCx, EvaluatedLayer, Layout, LayoutCx};
use mln_style::PropertyEvaluationParameters;
#[cfg(any(feature = "layer-fill", feature = "layer-line"))]
use mln_style::StyleValue as _;
use mln_style::crs::WorldMapping;
use mln_style::error::Error;
use mln_style::expression::{EvaluationContext, Image};
use mln_style::feature::{GeometryCollection, GeometryTileFeature};
use mln_style::layer::{ErasedLayerStyle as _, StyleLayerType};
#[cfg(feature = "layer-fill")]
use mln_style::layers::Fill;
#[cfg(feature = "layer-line")]
use mln_style::layers::Line;
#[cfg(feature = "layer-fill")]
use mln_style::layers::fill_layer::{needs_outlines, rounds_corners};
#[cfg(feature = "layer-fill")]
use mln_style::layers::fill_layer_properties::FillLayoutProperties;
#[cfg(feature = "layer-line")]
use mln_style::layers::line_layer_properties::LineLayoutProperties;
use mln_style::property::evaluated::Evaluated;
#[cfg(any(feature = "layer-fill", feature = "layer-line"))]
use mln_style::property::stage::PossiblyEvaluated;
use mln_style::tile_id::CanonicalTileID;

#[cfg(feature = "layer-fill")]
use crate::layers::fill::bucket::FillBucket;
#[cfg(feature = "layer-line")]
use crate::layers::line::bucket::LineBucket;
use crate::layers::sort_by_sort_key;
use crate::layers::tessellator::Tessellator;
#[cfg(feature = "layer-fill")]
use crate::layers::tile_units_per_ground_meter;

/// Only sorting and data-driven patterns need more than the selected indexes.
enum Features {
    Indexes(Vec<usize>),
    Evaluated(Vec<PatternFeature>),
}

impl Features {
    fn is_empty(&self) -> bool {
        match self {
            Features::Indexes(indexes) => indexes.is_empty(),
            Features::Evaluated(features) => features.is_empty(),
        }
    }
}

struct PatternFeature {
    i: usize,
    sort_key: f32,
    patterns: PatternLayerMap,
}

/// The template arguments of a `PatternLayout` instantiation.
pub(crate) trait PatternLayoutSpec: Send + Sized + 'static {
    /// The layer type the layout lays out.
    type Type: StyleLayerType;
    type Bucket: Bucket;
    type Layout: Clone + Send + Sync;

    fn evaluate_layout(layer: &EvaluatedLayer<Self::Type>, parameters: &PropertyEvaluationParameters) -> Self::Layout;
    fn pattern_property(layer: &EvaluatedLayer<Self::Type>) -> &Evaluated<Image>;
    /// Whether the layer type draws `feature`'s kind of geometry. A feature
    /// it doesn't draw stays out of the bucket and the feature index. The
    /// default draws every feature.
    fn draws(_feature: &dyn GeometryTileFeature) -> bool {
        true
    }
    /// Whether the layout of a group led by `leader` sorts its features by
    /// key (see the file comment).
    fn sorted(leader: &EvaluatedLayer<Self::Type>) -> bool;
    /// The sort key of `feature`, in the tile `canonical` of the world
    /// square of `world`, at `zoom`.
    fn sort_key(
        layout: &Self::Layout,
        feature: &dyn GeometryTileFeature,
        zoom: f64,
        canonical: &CanonicalTileID,
        world: &WorldMapping,
    ) -> f32;
    /// The bucket of the layout, with no features yet.
    fn create_bucket(layout: &Self::Layout, cx: &BuildCx<'_, Self::Type>) -> Self::Bucket;
    /// Adds `feature` to `bucket` and indexes the geometry it draws for queries.
    fn add_feature(
        bucket: &mut Self::Bucket,
        cx: &mut BuildCx<'_, Self::Type>,
        index: usize,
        feature: &dyn GeometryTileFeature,
        geometry: &GeometryCollection,
        patterns: &PatternLayerMap,
        tessellator: &mut Tessellator,
    );
    /// Finishes the layout of a bucket that has something to draw.
    fn finish(bucket: Self::Bucket) -> Option<Self::Bucket>;
    /// Records whether the layer `layer_id` draws a pattern that is an SDF
    /// image. The default does nothing.
    fn record_sdf_pattern(_bucket: &mut Self::Bucket, _layer_id: &str, _sdf: bool) {}
}

pub(crate) struct PatternLayout<S: PatternLayoutSpec> {
    features: Features,
    layout: Option<S::Layout>,
}

impl<S: PatternLayoutSpec> Layout<S::Type> for PatternLayout<S> {
    type Bucket = S::Bucket;

    /// Whether a layer of the group has a pattern.
    fn needs_resources(group: &[Arc<EvaluatedLayer<S::Type>>]) -> bool {
        uses_pattern::<S>(group)
    }

    /// Selects the features and records the patterns they need.
    fn new(cx: &mut LayoutCx<'_, S::Type>) -> Result<Self, Error> {
        let group = cx.layers();
        let sorted = S::sorted(&group[0]);
        let tile_layer = cx.source_layer()?;
        let available_images = cx.available_images();
        let unavailable_images = cx.unavailable_images();
        let zoom = cx.zoom();
        let canonical = cx.tile().canonical;
        let world = cx.world();

        let mut data_driven = Vec::new();
        for layer_properties in group {
            let pattern_property = S::pattern_property(layer_properties);
            if pattern_property.is_constant() {
                let pattern = pattern_property.faded();
                if !pattern.to.id().is_empty() {
                    cx.need_image(pattern.to.id(), ImageType::Pattern);
                    cx.need_image(pattern.from.id(), ImageType::Pattern);
                }
            } else {
                data_driven.push((&layer_properties.style.id, pattern_property));
            }
        }
        let context = cx.filter_context();
        let selection = cx.select(&tile_layer, context);
        if !sorted && data_driven.is_empty() {
            let indexes = selection.indexes(&tile_layer)?;
            let layout = (!indexes.is_empty()).then(|| S::evaluate_layout(&group[0], &cx.parameters()));
            return Ok(PatternLayout { features: Features::Indexes(indexes), layout });
        }

        let mut layout: Option<S::Layout> = None;
        let mut features: Vec<PatternFeature> = Vec::new();
        for i in selection.candidates(tile_layer.len()) {
            let feature = tile_layer.feature(i)?;
            if !S::draws(&feature) || !selection.selects(&feature) {
                continue;
            }
            let evaluated_layout = layout.get_or_insert_with(|| S::evaluate_layout(&group[0], &cx.parameters()));
            let mut pattern_dependency_map = PatternLayerMap::default();
            for &(layer_id, pattern_property) in &data_driven {
                let at = |zoom| {
                    pattern_property.evaluate_faded(
                        &EvaluationContext::with_zoom_feature(zoom, Some(&feature))
                            .with_available_images(Some(available_images))
                            .with_unavailable_images(Some(unavailable_images))
                            .with_canonical_tile_id(Some(&canonical))
                            .with_world(Some(world)),
                    )
                };
                let [min, mid, max] = [at(zoom - 1.0), at(zoom), at(zoom + 1.0)];

                // An empty pattern name means no pattern, so it is not an
                // image dependency.
                for pattern in [&min, &mid, &max] {
                    if !pattern.to.is_empty() {
                        cx.need_image(pattern.to.id(), ImageType::Pattern);
                    }
                }
                pattern_dependency_map.entry(layer_id.clone()).or_insert(PatternDependency {
                    min: min.to.id().to_owned(),
                    mid: mid.to.id().to_owned(),
                    max: max.to.id().to_owned(),
                });
            }

            let sort_key = if sorted { S::sort_key(evaluated_layout, &feature, zoom, &canonical, world) } else { 0.0 };
            features.push(PatternFeature { i, sort_key, patterns: pattern_dependency_map });
        }
        if sorted {
            sort_by_sort_key(&mut features, |f| f.sort_key);
        }

        Ok(PatternLayout { features: Features::Evaluated(features), layout })
    }

    fn build(self, cx: &mut BuildCx<'_, S::Type>) -> Result<Option<S::Bucket>, Error> {
        if self.features.is_empty() {
            return Ok(None);
        }
        let Some(layout) = self.layout else {
            return Ok(None);
        };
        let pattern_positions = cx.pattern_positions();
        let source_layer = cx.source_layer()?;
        let mut bucket = S::create_bucket(&layout, cx);

        let record_sdf_pattern = |bucket: &mut S::Bucket, layer_id: &str, image_id: &str| {
            if let Some(position) = pattern_positions.get(image_id) {
                S::record_sdf_pattern(bucket, layer_id, position.sdf);
            }
        };

        for layer_properties in cx.layers() {
            let pattern_property = S::pattern_property(layer_properties);
            if pattern_property.is_constant() {
                let pattern = pattern_property.faded();
                let layer_id = &layer_properties.style.base().id;
                record_sdf_pattern(&mut bucket, layer_id, pattern.from.id());
                record_sdf_pattern(&mut bucket, layer_id, pattern.to.id());
            }
        }

        Tessellator::with_shared(|tessellator| {
            let mut add = |i, patterns: &PatternLayerMap| -> Result<(), Error> {
                let feature = source_layer.feature(i)?;
                if !S::draws(&feature) {
                    return Ok(());
                }
                let geometries = feature.geometry()?;

                for (layer_id, pattern) in patterns {
                    record_sdf_pattern(&mut bucket, layer_id, &pattern.min);
                    record_sdf_pattern(&mut bucket, layer_id, &pattern.mid);
                    record_sdf_pattern(&mut bucket, layer_id, &pattern.max);
                }

                S::add_feature(&mut bucket, cx, i, &feature, &geometries, patterns, tessellator);
                Ok(())
            };
            match self.features {
                Features::Indexes(indexes) => {
                    let empty = PatternLayerMap::default();
                    indexes.into_iter().try_for_each(|i| add(i, &empty))
                }
                Features::Evaluated(features) => features.iter().try_for_each(|f| add(f.i, &f.patterns)),
            }
        })?;
        Ok(S::finish(bucket))
    }
}

#[cfg(feature = "layer-fill")]
pub(crate) struct FillLayoutSpec;

#[cfg(feature = "layer-fill")]
impl PatternLayoutSpec for FillLayoutSpec {
    type Type = Fill;
    type Bucket = FillBucket;
    type Layout = FillLayoutProperties<PossiblyEvaluated>;

    fn evaluate_layout(layer: &EvaluatedLayer<Fill>, parameters: &PropertyEvaluationParameters) -> Self::Layout {
        layer.style.layout.evaluate(parameters)
    }
    fn pattern_property(layer: &EvaluatedLayer<Fill>) -> &Evaluated<Image> {
        &layer.paint.fill_pattern
    }
    /// Whether the leader's unevaluated layout sets `fill-sort-key`.
    fn sorted(leader: &EvaluatedLayer<Fill>) -> bool {
        !leader.style.layout.fill_sort_key.is_undefined()
    }
    fn sort_key(
        layout: &Self::Layout,
        feature: &dyn GeometryTileFeature,
        zoom: f64,
        canonical: &CanonicalTileID,
        world: &WorldMapping,
    ) -> f32 {
        layout.fill_sort_key.evaluate(
            &EvaluationContext::with_zoom_feature(zoom, Some(feature))
                .with_canonical_tile_id(Some(canonical))
                .with_world(Some(world)),
        )
    }
    fn create_bucket(_layout: &Self::Layout, cx: &BuildCx<'_, Fill>) -> FillBucket {
        // Layers that differ in whether they round or outline lay out apart.
        let rounds_corners = cx.layers().first().is_some_and(|leader| rounds_corners(&leader.style));
        let needs_outlines = cx.layers().iter().any(|layer| needs_outlines(&layer.style));
        let units_per_meter =
            if rounds_corners { tile_units_per_ground_meter(cx.world(), cx.canonical()) } else { 0.0 };
        FillBucket::new(cx.binders(), cx.subdivision_granularity(), rounds_corners, needs_outlines, units_per_meter)
    }
    fn add_feature(
        bucket: &mut FillBucket,
        cx: &mut BuildCx<'_, Fill>,
        index: usize,
        feature: &dyn GeometryTileFeature,
        geometry: &GeometryCollection,
        patterns: &PatternLayerMap,
        tessellator: &mut Tessellator,
    ) {
        cx.index(index, geometry);
        if let Some(length) = bucket.add_geometry(geometry, cx.canonical(), tessellator) {
            cx.populate(&mut bucket.paint_property_binders, index, feature, length, None, Some(patterns));
        }
    }
    fn finish(mut bucket: FillBucket) -> Option<FillBucket> {
        bucket.finish();
        bucket.has_data().then_some(bucket)
    }
    fn record_sdf_pattern(bucket: &mut FillBucket, layer_id: &str, sdf: bool) {
        bucket.record_sdf_pattern(layer_id, sdf);
    }
}

#[cfg(feature = "layer-line")]
pub(crate) struct LineLayoutSpec;

#[cfg(feature = "layer-line")]
impl PatternLayoutSpec for LineLayoutSpec {
    type Type = Line;
    type Bucket = LineBucket;
    type Layout = LineLayoutProperties<PossiblyEvaluated>;

    fn evaluate_layout(layer: &EvaluatedLayer<Line>, parameters: &PropertyEvaluationParameters) -> Self::Layout {
        layer.style.layout.evaluate(parameters)
    }
    fn pattern_property(layer: &EvaluatedLayer<Line>) -> &Evaluated<Image> {
        &layer.paint.line_pattern
    }
    /// Whether the leader's unevaluated layout sets `line-sort-key`.
    fn sorted(leader: &EvaluatedLayer<Line>) -> bool {
        !leader.style.layout.line_sort_key.is_undefined()
    }
    fn sort_key(
        layout: &Self::Layout,
        feature: &dyn GeometryTileFeature,
        zoom: f64,
        canonical: &CanonicalTileID,
        world: &WorldMapping,
    ) -> f32 {
        layout.line_sort_key.evaluate(
            &EvaluationContext::with_zoom_feature(zoom, Some(feature))
                .with_canonical_tile_id(Some(canonical))
                .with_world(Some(world)),
        )
    }
    fn create_bucket(layout: &Self::Layout, cx: &BuildCx<'_, Line>) -> LineBucket {
        // Both cross-faded properties trigger layout when they change.
        let patterned = cx.layers().iter().any(|layer| {
            let paint = &layer.style.paint;
            !paint.line_pattern.value.is_undefined() || !paint.line_dasharray.value.is_undefined()
        });
        LineBucket::new(layout.clone(), cx.binders(), cx.tile(), cx.subdivision_granularity(), patterned)
    }
    fn add_feature(
        bucket: &mut LineBucket,
        cx: &mut BuildCx<'_, Line>,
        index: usize,
        feature: &dyn GeometryTileFeature,
        geometry: &GeometryCollection,
        patterns: &PatternLayerMap,
        tessellator: &mut Tessellator,
    ) {
        cx.index(index, geometry);
        bucket.add_geometry(geometry, feature, cx.canonical(), cx.world(), tessellator);
        if let Some(length) = bucket.finish_feature() {
            cx.populate(&mut bucket.paint_property_binders, index, feature, length, None, Some(patterns));
        }
    }
    fn finish(bucket: LineBucket) -> Option<LineBucket> {
        bucket.has_data().then_some(bucket)
    }
}

/// Whether a layer of `group` uses its `*-pattern` property, so that the
/// group's layout needs images.
pub(crate) fn uses_pattern<S: PatternLayoutSpec>(group: &[Arc<EvaluatedLayer<S::Type>>]) -> bool {
    group.iter().any(|layer_properties| {
        let pattern_property = S::pattern_property(layer_properties);
        !pattern_property.is_constant() || !pattern_property.faded().to.id().is_empty()
    })
}
