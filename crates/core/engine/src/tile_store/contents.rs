//! What a tile draws and answers queries with: its contents, built from one
//! load of its data. A tile keeps showing its contents while newer data or
//! work is pending, and the contents keep what they were built from (the
//! tile data, the resolved glyphs and images, and the leases on their atlas
//! bins), so queries and feature state read what is drawn.

use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

use glam::DMat4;
use mln_style::collections::{VecMap, VecSet};
use mln_style::crs::WorldMapping;
use mln_style::error::Error;
use mln_style::expression::GlobalStateMap;
use mln_style::hash::HashMap;
use mln_style::layer::ErasedLayerStyle;
use mln_style::range::Range;

use crate::draw::context::Context;
use crate::draw::dynamic_texture_atlas::{AtlasLease, BinUse, DynamicTextureAtlas};
use crate::draw::identity::SimpleIdentity;
use crate::draw::tile_render_data::TileAtlasTextures;
use crate::exec::pool::TaskGroup;
use crate::image::image_store::ImageType;
use crate::layer::binders::{PaintStep, RepaintTile};
use crate::layer::bucket::{ErasedBucket, LayerFeatureStates, dynamic_bucket, dynamic_bucket_mut};
use crate::layer::bucket_geometry::BucketGeometry;
use crate::layer::dynamic::{DynamicEvaluatedLayer, DynamicLayerType};
use crate::layer::layer_drawing::{BucketChanges, ChangedBuckets};
use crate::layer::layer_resource::{DrawResourceRef, HeldResources, LayerResource, LayoutResourceKey};
use crate::layer::layer_type::ErasedEvaluatedLayer;
use crate::layer::render_layer::ErasedLayerBucket;
use crate::layer::tile_layout::{Dependencies, Resolved};
use crate::log_target;
use crate::query::feature_index::{FeatureIndex, FeatureSelection, QueryLayers, QueryRegion, QueryResults};
use crate::query::{RenderedQueryOptions, SourceQueryOptions};
use crate::render::orchestrator::drop_on_workers;
use crate::render::tile::ViewPlace;
use crate::source::source_state::SourceFeatureState;
use crate::text::atlas::ImagePositions;
use crate::text::glyph::{GlyphID, GlyphPositions, color_scales};
use crate::text::glyph_store::{GlyphRanges, ShapeResults};
use crate::text::tagged_string::font_stack_hash;
use crate::tile::feature::Feature;
use crate::tile::{DataTileID, OverscaledTileID};
use crate::tile_store::dem::DemContents;
use crate::tile_store::raster::RasterContents;

/// A layout's buckets, each once, and the bucket of each layer it laid out,
/// with the values it laid the layer out with. The layers of a layout group
/// share their bucket. A frame finds a layer by its id once
/// ([`find`](Self::find)), and then by where it is ([`laid`](Self::laid)).
#[derive(Default)]
pub(crate) struct LayoutBuckets {
    buckets: Vec<Box<dyn ErasedBucket>>,
    laid: Vec<LaidLayer>,
    /// Where each layer is in `laid`, by its id.
    layers: HashMap<String, usize>,
}

/// A layer a layout laid out: the index of its bucket, and its values.
#[derive(Clone)]
struct LaidLayer {
    bucket: usize,
    layer: Arc<dyn ErasedEvaluatedLayer>,
}

impl LayoutBuckets {
    /// A layout's buckets with room for `layers` layers' values.
    #[must_use]
    pub(crate) fn with_capacity(layers: usize) -> Self {
        LayoutBuckets { buckets: Vec::new(), laid: Vec::with_capacity(layers), layers: HashMap::default() }
    }

    /// Adds `bucket`, the bucket of `layers`, for those of them that have
    /// none yet. Drops it if they all have one.
    pub(crate) fn add(
        &mut self,
        bucket: Box<dyn ErasedBucket>,
        layers: impl IntoIterator<Item = (String, Arc<dyn ErasedEvaluatedLayer>)>,
    ) {
        let index = self.buckets.len();
        let mut used = false;
        for (id, layer) in layers {
            self.layers.entry(id).or_insert_with(|| {
                used = true;
                self.laid.push(LaidLayer { bucket: index, layer });
                self.laid.len() - 1
            });
        }
        if used {
            self.buckets.push(bucket);
        }
    }

    /// Widens the known vertex heights of each source layer from its
    /// layout, without opening other layers of the tile.
    pub(crate) fn observe_heights(&self, ranges: &mut VecMap<String, Range<f32>>) {
        for laid in &self.laid {
            if let Some(range) = self.buckets[laid.bucket].height_range() {
                let name = &laid.layer.style().base().source_layer;
                let bounds = ranges.get_or_insert_with(name.as_str(), Range::default);
                bounds.min = bounds.min.min(range.min);
                bounds.max = bounds.max.max(range.max);
            }
        }
    }

    /// Gives each dynamic bucket the resources of its draw resources, which
    /// `hold` makes for the bucket's layer type.
    pub(crate) fn hold_resources(
        &mut self,
        mut hold: impl FnMut(&DynamicLayerType, &[DrawResourceRef]) -> HeldResources,
    ) {
        for laid in &self.laid {
            let Some(bucket) = dynamic_bucket_mut(&mut *self.buckets[laid.bucket]) else { continue };
            if bucket.draw_resources.is_empty() || !bucket.held.is_empty() {
                continue;
            }
            let Some(layer) = DynamicEvaluatedLayer::recover_ref(&*laid.layer) else { continue };
            bucket.held = hold(layer.dynamic_type(), &bucket.draw_resources);
        }
    }

    /// Calls `retry` for each dynamic bucket's held draw resources.
    pub(crate) fn retry_resources(&self, mut retry: impl FnMut(&HeldResources)) {
        for bucket in &self.buckets {
            if let Some(bucket) = dynamic_bucket(&**bucket)
                && !bucket.held.is_empty()
            {
                retry(&bucket.held);
            }
        }
    }

    /// Takes every dynamic bucket's held draw resources so strong ownership
    /// drops synchronously on the render thread before the buckets are freed
    /// on workers.
    pub(crate) fn take_held_resources(&mut self) -> Vec<Arc<LayerResource>> {
        let mut held = Vec::new();
        for bucket in &mut self.buckets {
            if let Some(bucket) = dynamic_bucket_mut(&mut **bucket) {
                held.append(&mut bucket.held.0);
            }
        }
        held
    }

    /// Whether every file that the dynamic buckets draw with has loaded or
    /// failed.
    pub(crate) fn resources_settled(&self) -> bool {
        self.buckets.iter().filter_map(|bucket| dynamic_bucket(&**bucket)).all(|bucket| bucket.held.are_settled())
    }

    /// Frees the room for the values of layers that weren't laid out.
    pub(crate) fn shrink_to_fit(&mut self) {
        self.laid.shrink_to_fit();
    }

    /// The bucket of the layer `layer_id`.
    #[inline]
    pub(crate) fn get(&self, layer_id: &str) -> Option<ErasedLayerBucket<'_>> {
        self.laid(self.find(layer_id)?)
    }

    /// Where the layer `layer_id` is among the layers laid out, which
    /// [`laid`](Self::laid) takes.
    #[inline]
    pub(crate) fn find(&self, layer_id: &str) -> Option<usize> {
        self.layers.get(layer_id).copied()
    }

    /// The bucket of the layer at `index` among those laid out, which
    /// [`find`](Self::find) gave.
    #[inline]
    pub(crate) fn laid(&self, index: usize) -> Option<ErasedLayerBucket<'_>> {
        Some(self.layer_bucket(self.laid.get(index)?))
    }

    fn layer_bucket<'a>(&'a self, laid: &'a LaidLayer) -> ErasedLayerBucket<'a> {
        ErasedLayerBucket { bucket: &*self.buckets[laid.bucket], bucket_index: laid.bucket, layer: &*laid.layer }
    }

    /// The number of layers laid out.
    #[cfg(any(test, feature = "bench"))]
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.layers.len()
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn contains_key(&self, layer_id: &str) -> bool {
        self.layers.contains_key(layer_id)
    }

    /// The layers laid out, with their buckets, in no order.
    #[cfg(test)]
    pub(crate) fn iter(&self) -> impl Iterator<Item = (&String, ErasedLayerBucket<'_>)> + '_ {
        self.layers.iter().map(|(id, &index)| (id, self.layer_bucket(&self.laid[index])))
    }

    /// The layers laid out, each with the index of its bucket and the values
    /// it was laid out with, in no order.
    pub(crate) fn laid_layers(&self) -> impl Iterator<Item = (&String, usize, &Arc<dyn ErasedEvaluatedLayer>)> + '_ {
        self.layers.iter().map(|(id, &index)| {
            let laid = &self.laid[index];
            (id, laid.bucket, &laid.layer)
        })
    }

    /// The number of buckets, each of which some layer renders.
    pub(crate) fn bucket_count(&self) -> usize {
        self.buckets.len()
    }

    /// The bucket at `index`, as [`ErasedLayerBucket::bucket_index`] gives it.
    pub(crate) fn bucket(&self, index: usize) -> Option<&dyn ErasedBucket> {
        Some(&**self.buckets.get(index)?)
    }

    /// The buckets, each once.
    pub(crate) fn buckets(&self) -> impl Iterator<Item = &dyn ErasedBucket> + '_ {
        self.buckets.iter().map(|bucket| &**bucket)
    }

    pub(crate) fn buckets_mut(&mut self) -> impl Iterator<Item = &mut dyn ErasedBucket> + '_ {
        self.buckets.iter_mut().map(|bucket| &mut **bucket)
    }
}

/// A layout: each layer's bucket, and the feature index.
pub(crate) struct LayoutResult {
    pub(crate) layer_render_data: LayoutBuckets,
    pub(crate) feature_index: Arc<FeatureIndex>,
}

impl LayoutResult {
    #[must_use]
    pub(crate) fn new(layer_render_data: LayoutBuckets, feature_index: Arc<FeatureIndex>) -> Self {
        LayoutResult { layer_render_data, feature_index }
    }

    /// The bucket of `layer_impl`'s layer, if it was laid out as a layer
    /// of the same type. A tile shows its contents until a relayout for a
    /// changed layer arrives, so a layer that changed type meanwhile finds
    /// nothing.
    #[inline]
    pub(crate) fn layer_bucket(&self, layer_impl: &dyn ErasedLayerStyle) -> Option<ErasedLayerBucket<'_>> {
        let result = self.layer_render_data.get(&layer_impl.base().id)?;
        if result.layer.style().type_name() != layer_impl.type_name() {
            return None;
        }
        Some(result)
    }

    /// Brings the buckets' feature state to `states`, for the features of
    /// the data they were built from. Returns the ids of the buckets whose
    /// vertex data changed.
    pub(crate) fn set_feature_state(&mut self, states: &LayerFeatureStates) -> Vec<SimpleIdentity> {
        let mut changed = Vec::new();
        let Some(layers) = self.feature_index.data() else {
            return changed;
        };
        if states.is_empty() {
            return changed;
        }
        let LayoutBuckets { buckets, laid, layers: ids } = &mut self.layer_render_data;
        for (layer_id, &index) in ids.iter() {
            let laid = &laid[index];
            let source_layer_id = &laid.layer.style().base().source_layer;
            // The worker got the layer from the same data.
            if let Ok(Some(source_layer)) = layers.layer(source_layer_id) {
                let Some(feature_states) = states.get(source_layer_id) else {
                    continue;
                };
                if feature_states.is_empty() {
                    continue;
                }
                let bucket = &mut buckets[laid.bucket];
                if bucket.set_feature_state(feature_states, &source_layer, layer_id) {
                    changed.push(bucket.id());
                }
            }
        }
        changed
    }
}

/// The atlas pages a layout draws its glyphs and images from. Dropping it
/// gives their bins back.
pub(crate) struct TileAtlases {
    pub(crate) glyphs: AtlasLease,
    pub(crate) images: AtlasLease,
    /// Where the layout's patterns are, which drawing them and feature state
    /// read.
    pub(crate) pattern_positions: ImagePositions,
}

/// What a tile's dependencies resolved to, with the leases on the atlas
/// bins their positions name. `atlases` is `None` for a layout that waited
/// for nothing.
#[derive(Clone, Default)]
pub(crate) struct Answer {
    pub(crate) resolved: Arc<Resolved>,
    pub(crate) atlases: Option<Rc<TileAtlases>>,
    /// The glyph ranges it lacked glyphs of because they failed to load.
    pub(crate) failed_glyphs: GlyphRanges,
    /// The layout resources it lacked because they failed to load or decode.
    pub(crate) failed_layer_resources: VecSet<LayoutResourceKey>,
    /// Keeps resolved layout resources alive while the tile's layout runs and
    /// while the installed tile is shown, so sibling tiles share the cached
    /// decode without re-fetching.
    pub(crate) held_layer_resources: VecMap<LayoutResourceKey, Arc<LayerResource>>,
    /// Repack when a later layout may need fewer atlas bins.
    pub(crate) atlas_overflowed: bool,
    /// A later layout should retry a failed sprite
    /// instead of reusing this answer's missing or lower-resolution images.
    pub(crate) failed_sprite: bool,
}

impl Answer {
    /// This answer cut down to what `deps` use: the positions and missing
    /// images they name, with leases on only those bins of the same pages.
    /// `None` if it holds nothing else.
    pub(crate) fn trimmed(&self, deps: &Dependencies, atlas: &mut DynamicTextureAtlas) -> Option<Answer> {
        let resolved = &*self.resolved;
        let atlases = self.atlases.as_ref()?;

        let mut shaping = ShapeResults::new();
        let mut glyphs = GlyphPositions::new();
        let mut keep = |stack, id: GlyphID, mask| {
            if let Some(&pos) = resolved.glyphs.glyphs.get(&stack).and_then(|map| map.get(&id)) {
                glyphs.glyphs.entry(stack).or_default().insert(id, pos);
            } else if let Some(positions) = resolved.glyphs.color.get(&stack) {
                for scale in color_scales(mask) {
                    if let Some(&pos) = positions.get(&(id, scale)) {
                        glyphs.color.entry(stack).or_default().insert((id, scale), pos);
                    }
                }
            }
        };
        for (&stack, request) in &deps.glyphs.glyphs {
            for (&id, &mask) in &request.ids {
                keep(stack, id, mask);
            }
        }
        for (font_stack, types) in &deps.glyphs.shapes {
            let Some(shaped) = resolved.shaping.get(font_stack) else {
                continue;
            };
            let stack_hash = font_stack_hash(font_stack);
            for (key, texts) in types {
                let Some(shaped) = shaped.get(key) else {
                    continue;
                };
                for (text, demand) in texts {
                    if let Some(result) = shaped.get(text) {
                        let kept = shaping.entry(font_stack.clone()).or_default().entry(key.clone()).or_default();
                        kept.insert(text.clone(), Arc::clone(result));
                        for &(palette, scale_mask) in demand.requests() {
                            let stack = palette.stack(stack_hash);
                            for glyph in &result.glyphs {
                                keep(stack, glyph.id, scale_mask);
                            }
                        }
                    }
                }
            }
        }
        let images_of = |positions: &ImagePositions, kind: ImageType| -> ImagePositions {
            positions
                .iter()
                .filter(|(id, _)| deps.images.get(*id).is_some_and(|request| request.uses(kind)))
                .map(|(id, position)| (id.clone(), position.clone()))
                .collect()
        };
        let icons = images_of(&resolved.icons, ImageType::Icon);
        let patterns = images_of(&resolved.patterns, ImageType::Pattern);
        let missing_images: VecSet<_> =
            resolved.missing_images.iter().filter(|id| deps.images.contains_key(*id)).cloned().collect();
        let layer_resources: VecMap<_, _> = resolved
            .layer_resources
            .iter()
            .filter(|(key, _)| deps.layer_resources.contains(*key))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        let failed_layer_resources: VecSet<_> =
            self.failed_layer_resources.iter().filter(|key| deps.layer_resources.contains(*key)).cloned().collect();
        let held_layer_resources: VecMap<_, _> = self
            .held_layer_resources
            .iter()
            .filter(|(key, _)| deps.layer_resources.contains(*key))
            .map(|(key, value)| (key.clone(), Arc::clone(value)))
            .collect();

        let glyph_count = |positions: &GlyphPositions| {
            positions.glyphs.values().map(BTreeMap::len).sum::<usize>()
                + positions.color.values().map(BTreeMap::len).sum::<usize>()
        };
        let shaping_count = |shaping: &ShapeResults| {
            shaping.values().flat_map(|types| types.values()).map(BTreeMap::len).sum::<usize>()
        };
        if glyph_count(&glyphs) == glyph_count(&resolved.glyphs)
            && shaping_count(&shaping) == shaping_count(&resolved.shaping)
            && icons.len() == resolved.icons.len()
            && patterns.len() == resolved.patterns.len()
            && missing_images.len() == resolved.missing_images.len()
            && layer_resources.len() == resolved.layer_resources.len()
        {
            return None;
        }

        let keep_bin = |bin: &BinUse| match bin {
            BinUse::Image(id, ImageType::Icon) => icons.contains_key(id),
            BinUse::Image(id, ImageType::Pattern) => patterns.contains_key(id),
            BinUse::Glyph(stack, id, 0) => glyphs.glyphs.get(stack).is_some_and(|map| map.contains_key(id)),
            BinUse::Glyph(stack, id, scale) => {
                glyphs.color.get(stack).is_some_and(|map| map.contains_key(&(*id, *scale)))
            }
            BinUse::Dummy => true,
        };
        let glyph_lease = atlas.retain(&atlases.glyphs, keep_bin);
        let image_lease = atlas.retain(&atlases.images, keep_bin);
        let resolved = Resolved { glyphs, shaping, icons, patterns: patterns.clone(), missing_images, layer_resources };
        let atlases = TileAtlases { glyphs: glyph_lease, images: image_lease, pattern_positions: patterns };
        Some(Answer {
            resolved: Arc::new(resolved),
            atlases: Some(Rc::new(atlases)),
            failed_glyphs: self.failed_glyphs.clone(),
            failed_layer_resources,
            held_layer_resources,
            atlas_overflowed: self.atlas_overflowed,
            failed_sprite: self.failed_sprite,
        })
    }
}

/// What a geometry tile draws: a layout of one load of its data.
pub struct GeometryContents {
    /// The buckets, and the feature index, which holds the data the layout
    /// was built from.
    pub(crate) result: LayoutResult,
    /// What its glyphs and images resolved to, with the leases on their bins.
    pub(crate) answer: Answer,
    /// What the layout used and asked for.
    pub(crate) deps: Rc<Dependencies>,
    pub(crate) textures: TileAtlasTextures,
    /// The geometry the buckets' uploads moved into the context's stores.
    pub(crate) bucket_geometry: BucketGeometry,
    /// Whether a layer's new values asked for a layout, which these
    /// contents' buckets couldn't repaint to (`layer_properties_updated`):
    /// it asks once.
    pub(crate) relayout_asked: bool,
    /// The `(SourceStyle::version, draws)` last applied to these contents
    /// while not held for fade, so unchanged frames skip re-scanning every
    /// layer of the source.
    pub(crate) synced_style: Option<(u64, bool)>,
}

/// Where a tile's buckets write their values again, when a layer's values
/// change ([`PaintBinders::repaint`](crate::layer::binders::PaintBinders::repaint)):
/// the tile, the world square, and its source's feature states.
pub(crate) struct RepaintPlace<'a> {
    pub(crate) tile: &'a DataTileID,
    pub(crate) world: &'a WorldMapping,
    pub(crate) states: &'a LayerFeatureStates,
    pub(crate) transforms: &'a crate::layer::feature_transform::SourceTransforms,
}

/// What a layer's new values did to a tile's contents
/// (`layer_properties_updated`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LayerUpdate {
    /// Whether the tile draws the layer.
    pub(crate) draws: bool,
    pub(crate) animated: Option<SimpleIdentity>,
    /// Whether the tile needs laying out again for them.
    pub(crate) relayout: bool,
}

/// Shared camera, layer, ground, and option context for a rendered-feature query.
pub(crate) struct RenderedFeatureQuery<'a> {
    pub(crate) near_distance: f64,
    pub(crate) screen: &'a [crate::geo::ScreenCoordinate],
    pub(crate) ground: Option<crate::query::feature_index::QueryGround<'a>>,
    pub(crate) view: &'a crate::camera::View,
    pub(crate) layers: &'a QueryLayers<'a>,
    pub(crate) options: &'a RenderedQueryOptions,
    pub(crate) global_state: Option<&'a GlobalStateMap>,
    pub(crate) proj_matrix: &'a DMat4,
}

impl GeometryContents {
    pub(crate) fn new(result: LayoutResult, answer: Answer, deps: Dependencies) -> Self {
        let textures = answer.atlases.as_ref().map_or_else(TileAtlasTextures::default, |atlases| {
            TileAtlasTextures::new(atlases.glyphs.page(), atlases.images.page())
        });
        GeometryContents {
            result,
            answer,
            deps: Rc::new(deps),
            textures,
            bucket_geometry: BucketGeometry::default(),
            relayout_asked: false,
            synced_style: None,
        }
    }

    pub(crate) fn pattern_positions(&self) -> Option<&ImagePositions> {
        self.answer.atlases.as_ref().map(|atlases| &atlases.pattern_positions)
    }

    /// Whether a bucket is new or changed since its last upload.
    pub(crate) fn needs_upload(&self) -> bool {
        self.result.layer_render_data.buckets().any(ErasedBucket::needs_upload)
    }

    /// Readies the buckets that are new or changed since their last upload
    /// for the tile's draws ([`ErasedBucket::upload`]), moving their geometry
    /// into `context`'s stores.
    pub(crate) fn upload(&mut self, context: &mut Context) {
        for bucket in self.result.layer_render_data.buckets_mut() {
            if bucket.needs_upload() {
                bucket.upload(&mut self.bucket_geometry, context);
            }
        }
        self.bucket_geometry.shrink();
    }

    /// Brings the buckets' feature state to `states`, for the features of
    /// the data they were built from, and adds the buckets whose vertex data
    /// that changed to `changed`.
    pub(crate) fn set_feature_state(&mut self, states: &LayerFeatureStates, changed: &mut ChangedBuckets) {
        for id in self.result.set_feature_state(states) {
            changed.mark(id, BucketChanges { paint: true, ..BucketChanges::default() });
        }
    }

    /// The largest query radius of `layers`' buckets.
    pub(crate) fn query_padding(&self, layers: &QueryLayers<'_>) -> f32 {
        let mut query_padding: f32 = 0.0;
        for layer in layers.values() {
            let evaluated = &layer.base().evaluated_properties;
            query_padding = query_padding.max(evaluated.entry().query_radius(self, evaluated));
        }
        query_padding
    }

    /// Adds the rendered features of tile `id` in `query_geometry` to
    /// `result`. Over `query.ground`, where `query.screen` points meet it,
    /// the features of layers that stand on it are found where they stand.
    /// With `whole_tile`, every feature of the tile is a candidate.
    pub(crate) fn query_rendered_features(
        &self,
        (id, mask): (&OverscaledTileID, &crate::layer::TileMask),
        result: &mut QueryResults,
        query_geometry: &mln_style::feature::GeometryCoordinates,
        whole_tile: bool,
        query: &RenderedFeatureQuery<'_>,
        feature_state: &SourceFeatureState,
    ) -> Result<(), Error> {
        if self.result.feature_index.data().is_none() {
            return Ok(());
        }
        let query_padding = self.query_padding(query.layers);
        let projector = crate::camera::TileProjector::with_data(
            query.view,
            &id.to_unwrapped(),
            query.view.projection_data_with(&id.to_unwrapped(), query.proj_matrix),
        );
        let selection = FeatureSelection {
            layers: query.layers,
            options: query.options,
            global_state: query.global_state,
            tile_id: id,
            feature_state: Some(feature_state),
            world: query.view.world(),
        };
        let tile_size = mln_style::constants::TILE_SIZE_D * f64::from(id.overscale_factor());
        let scale = 2f64.powf(query.view.zoom() - f64::from(id.overscaled_z));
        let region = QueryRegion {
            near_distance: query.near_distance,
            mask,
            contents: self,
            geometry: query_geometry,
            screen: query.screen,
            ground: query
                .ground
                .map(|ground| crate::render::terrain::TileGround::new(ground.elevation, id.to_unwrapped())),
            whole_tile,
            view: query.view,
            projector: &projector,
            tile_id: id,
            pixels_to_tile_units: (f64::from(mln_style::constants::EXTENT) / tile_size / scale) as f32,
            global_state: query.global_state,
            padding: query_padding * query.view.max_pitch_scale_factor() as f32,
        };
        self.result.feature_index.query(result, &selection, &region)
    }

    /// Adds the features of tile `id` that `options` select to `result`:
    /// those of the source layers it names, or for data of one layer, such
    /// as GeoJSON's, those of that layer whatever it names, in
    /// longitude/latitude as `world`, the map's mapping, gives them.
    pub(crate) fn query_source_features(
        &self,
        id: &DataTileID,
        result: &mut Vec<Feature>,
        options: &SourceQueryOptions,
        global_state: Option<&GlobalStateMap>,
        world: &WorldMapping,
    ) -> Result<(), Error> {
        let Some(data) = self.result.feature_index.data() else {
            return Ok(());
        };
        if matches!(data, crate::tile::TileData::Features(_) | crate::tile::TileData::Parts(_)) {
            // Ignore the source layer: there is only one.
            if let Some(layer) = data.layer("")? {
                query_layer_source_features(&layer, result, options, global_state, id, world)?;
            }
            return Ok(());
        }
        // No source layers, specified, nothing to do
        let Some(source_layers) = &options.source_layers else {
            tracing::warn!(target: log_target::GENERAL, "At least one sourceLayer required");
            return Ok(());
        };
        for source_layer in source_layers {
            // Gather the features of every source layer.
            if let Some(layer) = data.layer(source_layer)? {
                let start = result.len();
                query_layer_source_features(&layer, result, options, global_state, id, world)?;
                for feature in &mut result[start..] {
                    feature.source_layer.clone_from(source_layer);
                }
            }
        }
        Ok(())
    }
}

/// What a tile draws. Every variant is renderable; a non-renderable tile has
/// `Tile::shown == None`.
pub(crate) enum Contents {
    Geometry(Box<GeometryContents>),
    /// A raster tile's image.
    Raster(RasterContents),
    /// A raster-dem tile's DEM.
    Dem(DemContents),
    /// A tile without data (empty geometry, raster, or raster-dem): it draws
    /// nothing in its place.
    Empty,
}

impl Contents {
    /// The bucket or the raster or raster-dem contents that these contents
    /// show at `place`, with their active mask stamp and DEM border generation.
    pub(crate) fn stamp(
        &self,
        place: ViewPlace,
        mask: &crate::tile_store::tile_mask::TileMask,
    ) -> Option<(SimpleIdentity, [u64; 2])> {
        match (self, place) {
            (Contents::Geometry(contents), ViewPlace::Laid(index)) => {
                let bucket = contents.result.layer_render_data.laid(index)?.bucket;
                let resources = dynamic_bucket(bucket).map_or(0, |bucket| bucket.held.revision());
                Some((bucket.id(), [resources, 0]))
            }
            (Contents::Raster(raster), ViewPlace::Own) => Some(raster.stamp(mask)),
            (Contents::Dem(dem), ViewPlace::Own) => Some(dem.stamp(mask)),
            _ => None,
        }
    }

    pub(crate) fn geometry(&self) -> Option<&GeometryContents> {
        match self {
            Contents::Geometry(contents) => Some(contents),
            Contents::Raster(_) | Contents::Dem(_) | Contents::Empty => None,
        }
    }

    pub(crate) fn geometry_mut(&mut self) -> Option<&mut GeometryContents> {
        match self {
            Contents::Geometry(contents) => Some(contents),
            Contents::Raster(_) | Contents::Dem(_) | Contents::Empty => None,
        }
    }

    /// The bucket of `layer_impl`'s layer in a geometry tile's layout.
    pub(crate) fn bucket(&self, layer_impl: &dyn ErasedLayerStyle) -> Option<&dyn ErasedBucket> {
        Some(self.geometry()?.result.layer_bucket(layer_impl)?.bucket)
    }

    /// Whether a layer with `layer_properties` draws from these contents:
    /// for a geometry tile, whether its layout has the layer, whose render
    /// data then takes the new properties. Where their data-driven values
    /// changed, its bucket writes them again from the tile's data at
    /// `place` ([`GeometryContents::repaint`]), or the tile lays out again.
    pub(crate) fn layer_properties_updated(
        &mut self,
        layer_properties: &Arc<dyn ErasedEvaluatedLayer>,
        place: &RepaintPlace<'_>,
    ) -> LayerUpdate {
        let Contents::Geometry(contents) = self else {
            return LayerUpdate { draws: !matches!(self, Contents::Empty), ..LayerUpdate::default() };
        };
        contents.layer_properties_updated(layer_properties, place)
    }
}

impl GeometryContents {
    /// [`Contents::layer_properties_updated`] of a geometry tile.
    fn layer_properties_updated(
        &mut self,
        layer_properties: &Arc<dyn ErasedEvaluatedLayer>,
        place: &RepaintPlace<'_>,
    ) -> LayerUpdate {
        let layer_impl = layer_properties.style();
        let Some(index) = self.result.layer_render_data.find(&layer_impl.base().id) else {
            return LayerUpdate::default();
        };
        let laid = &self.result.layer_render_data.laid[index];
        // A layer that changed type meanwhile isn't laid out (see
        // `layer_bucket`).
        if laid.layer.style().type_name() != layer_impl.type_name() {
            return LayerUpdate::default();
        }
        let mut update = LayerUpdate { draws: true, ..LayerUpdate::default() };
        if Arc::ptr_eq(&laid.layer, layer_properties) {
            return update;
        }
        let same_style = std::ptr::addr_eq(laid.layer.style(), layer_impl);
        let previous = &laid.layer;
        let same_mask = previous.has_same_constants(layer_properties.as_ref());
        let old_style = previous.style();
        if !same_style && old_style.relayout_difference(layer_impl) {
            // The source already requested a new layout.
            return update;
        }
        let step = if !old_style.repaints_rows() {
            PaintStep::Unchanged
        } else if !same_mask || (!same_style && old_style.layout_difference(layer_impl)) {
            PaintStep::Rebuild
        } else if !previous.has_feature_transition() && !layer_properties.has_feature_transition() {
            PaintStep::Unchanged
        } else {
            let bucket = &mut self.result.layer_render_data.buckets[laid.bucket];
            let step = bucket.step(&layer_impl.base().id, layer_properties.paint());
            if step == PaintStep::Updated {
                update.animated = Some(bucket.id());
            }
            step
        };
        if step == PaintStep::Rebuild {
            if self.relayout_asked {
                return update;
            }
            if !self.repaint(index, layer_properties, place) {
                self.relayout_asked = true;
                update.relayout = true;
                return update;
            }
        } else if !same_mask {
            return update;
        }
        self.result.layer_render_data.laid[index].layer = Arc::clone(layer_properties);
        update
    }

    /// Brings the bucket of the laid layer `index` to the paint values of
    /// `layer_properties`, from the tile's data, at `place`
    /// ([`ErasedBucket::repaint`]).
    fn repaint(
        &mut self,
        index: usize,
        layer_properties: &Arc<dyn ErasedEvaluatedLayer>,
        place: &RepaintPlace<'_>,
    ) -> bool {
        let Some(layers) = self.result.feature_index.data() else {
            return false;
        };
        let style = layer_properties.style();
        // A transform can replace or reorder the source features.
        if place.transforms.for_layer(&style.base().id).is_some() {
            return false;
        }
        let source_layer_id = &style.base().source_layer;
        let Ok(Some(source_layer)) = layers.layer(source_layer_id) else {
            return false;
        };
        let tile = RepaintTile {
            zoom: f32::from(place.tile.overscaled_z),
            canonical: &place.tile.canonical,
            world: place.world,
            layer: &source_layer,
            states: place.states.get(source_layer_id),
        };
        let LayoutBuckets { buckets, laid, .. } = &mut self.result.layer_render_data;
        buckets[laid[index].bucket].repaint(
            &style.base().id,
            layer_properties.paint(),
            &tile,
            &mut self.bucket_geometry,
        )
    }
}

/// Lets go of a tile's contents. A layout's buckets and feature index are
/// freed on `pool`, the renderer's workers, since a view that drops many
/// tiles would otherwise spend frames freeing them; the atlas leases and
/// strong [`LayerResource`] ownership drop here, on the render thread, while
/// any orphaned [`LayerResource`] payloads are freed on `pool`.
pub(crate) fn release(contents: Contents, pool: &TaskGroup) {
    if let Contents::Geometry(geometry) = contents {
        let GeometryContents { result: LayoutResult { mut layer_render_data, feature_index }, mut answer, .. } =
            *geometry;
        let mut held = layer_render_data.take_held_resources();
        held.extend(std::mem::take(&mut answer.held_layer_resources).into_iter().map(|(_, resource)| resource));
        drop(answer);
        let orphaned: Vec<LayerResource> =
            held.into_iter().filter_map(|resource| Arc::try_unwrap(resource).ok()).collect();
        drop_on_workers(pool, (layer_render_data, feature_index, orphaned));
    }
}

/// The feature loop of a tile's source query, of tile `id` of a map whose
/// mapping is `world`.
pub(crate) fn query_layer_source_features(
    layer: &crate::tile::TileLayer<'_>,
    result: &mut Vec<Feature>,
    options: &SourceQueryOptions,
    global_state: Option<&GlobalStateMap>,
    id: &DataTileID,
    world: &WorldMapping,
) -> Result<(), Error> {
    for i in 0..layer.len() {
        let feature = layer.feature(i)?;

        // Apply filter, if any
        if let Some(filter) = &options.filter {
            let context =
                mln_style::expression::EvaluationContext::with_zoom_feature(f64::from(id.overscaled_z), Some(&feature))
                    .with_global_state(global_state);
            if !filter.evaluate(&context) {
                continue;
            }
        }

        let converted = crate::tile::convert_feature(&feature, &*feature.geometry()?, &id.canonical, world)?;
        result.push(Feature::from(converted));
    }
    Ok(())
}
