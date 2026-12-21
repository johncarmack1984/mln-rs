//! Tile-layout feature transforms ([`FeatureTransformer`]): hooks that modify
//! or drop features of other layers (built-in or plugin) while their tiles are
//! built on tile workers.
//!
//! Planning runs on the render thread per style version, while execution runs
//! on tile workers during layout and produces a sparse overlay so untouched
//! features pay no copying or wire cost.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use mln_style::collections::{VecMap, VecSet};
use mln_style::crs::WorldMapping;
use mln_style::error::Error;
use mln_style::expression::{
    Dependency, EvaluationContext, GlobalStateMap, collect_global_state_refs, collect_host_function_refs,
    host_function_refs_intersect,
};
use mln_style::feature::{GeometryCollection, GeometryCoordinates, GeometryTileFeature, Identifier};
use mln_style::filter::Filter;
use mln_style::geometry::{FeatureType, Point};
use mln_style::hash::HashMap;
use mln_style::layer::SourceKind;
use mln_style::types::VisibilityType;
use mln_style::{Style, sort};
use mln_wire::{Reader, Wire, Writer};

use crate::exec::panic;
use crate::layer::layer_type::ErasedEvaluatedLayer;
use crate::tile::{OverscaledTileID, TileData, TileLayer};
use crate::worker::job::SourceKey;
use crate::{Registry, log_target};

/// How a [`FeatureTransformer`] behaves when its auxiliary source yields zero
/// matching features for a tile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, mln_wire::Wire)]
pub enum EmptyAuxBehavior {
    /// Leave the target layer untouched without invoking `transform`.
    #[default]
    PassThrough,
    /// Invoke `transform` even when the auxiliary tile has zero matching
    /// features (for example, an intersection / keep-inside mask).
    Run,
}

/// Optional auxiliary geometry source referenced during planning.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AuxRef<'a> {
    #[default]
    None,
    /// Another style layer whose `source`, `source-layer`, `filter`, and zoom
    /// range supply auxiliary features.
    Layer(&'a str),
    /// A style source and source-layer directly, with no filter.
    Source { source: &'a str, source_layer: &'a str },
}

/// Metadata and bounding box for a feature loaded inside [`TransformContext`].
#[derive(Clone, Debug, PartialEq)]
pub struct TransformFeatureMeta {
    pub feature_index: usize,
    pub feature_type: FeatureType,
    pub ring_count: usize,
    pub id: Identifier,
    pub bounds: Option<[i16; 4]>,
}

/// A single sparse edit applied to a target feature by a transform.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq)]
pub enum FeatureEdit {
    Dropped,
    Geometry { feature_type: FeatureType, rings: GeometryCollection },
}

fn feature_type_to_u8(ft: FeatureType) -> u8 {
    match ft {
        FeatureType::Unknown => 0,
        FeatureType::Point => 1,
        FeatureType::LineString => 2,
        FeatureType::Polygon => 3,
    }
}

fn feature_type_from_u8(tag: u8) -> Option<FeatureType> {
    match tag {
        0 => Some(FeatureType::Unknown),
        1 => Some(FeatureType::Point),
        2 => Some(FeatureType::LineString),
        3 => Some(FeatureType::Polygon),
        _ => None,
    }
}

impl Wire for FeatureEdit {
    fn write(&self, w: &mut Writer<'_>) {
        match self {
            FeatureEdit::Dropped => w.push(0),
            FeatureEdit::Geometry { feature_type, rings } => {
                w.push(1);
                w.push(feature_type_to_u8(*feature_type));
                rings.len().write(w);
                for ring in rings.iter() {
                    ring.len().write(w);
                    for p in ring {
                        p.x.write(w);
                        p.y.write(w);
                    }
                }
            }
        }
    }

    fn read(r: &mut Reader<'_>) -> Option<Self> {
        match r.byte()? {
            0 => Some(FeatureEdit::Dropped),
            1 => {
                let feature_type = feature_type_from_u8(r.byte()?)?;
                let ring_count = r.length()?;
                let mut rings = Vec::with_capacity(ring_count);
                for _ in 0..ring_count {
                    let pt_count = r.length()?;
                    let mut ring: GeometryCoordinates = Vec::with_capacity(pt_count);
                    for _ in 0..pt_count {
                        let x = i16::read(r)?;
                        let y = i16::read(r)?;
                        ring.push(Point::new(x, y));
                    }
                    rings.push(ring);
                }
                Some(FeatureEdit::Geometry { feature_type, rings: GeometryCollection::from(rings) })
            }
            _ => r.fail_tag(),
        }
    }
}

/// Sparse set of edits produced by running a layer group's transform chain on
/// one tile's source layer. Kept sorted by original feature index.
#[doc(hidden)]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TransformedFeatures {
    edits: Vec<(u32, FeatureEdit)>,
    has_drops: bool,
}

impl TransformedFeatures {
    pub(crate) fn from_edits(mut edits: Vec<(u32, FeatureEdit)>) -> Self {
        sort::sort_by_key(&mut edits, |(idx, _)| *idx);
        // Keep the last edit for any index if written more than once.
        let mut deduped: Vec<(u32, FeatureEdit)> = Vec::with_capacity(edits.len());
        for (idx, edit) in edits {
            if let Some(last) = deduped.last_mut()
                && last.0 == idx
            {
                last.1 = edit;
            } else {
                deduped.push((idx, edit));
            }
        }
        let has_drops = deduped.iter().any(|(_, edit)| matches!(edit, FeatureEdit::Dropped));
        TransformedFeatures { edits: deduped, has_drops }
    }

    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.edits.is_empty()
    }

    #[must_use]
    pub(crate) fn has_drops(&self) -> bool {
        self.has_drops
    }

    #[inline]
    #[must_use]
    pub(crate) fn get(&self, index: usize) -> Option<&FeatureEdit> {
        let index = u32::try_from(index).ok()?;
        let at = self.edits.binary_search_by_key(&index, |(idx, _)| *idx).ok()?;
        Some(&self.edits[at].1)
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_dropped(&self, index: usize) -> bool {
        matches!(self.get(index), Some(FeatureEdit::Dropped))
    }

    /// Merges `next` on top of `self`, returning the combined sparse edit set.
    fn merge(&self, next: TransformedFeatures) -> TransformedFeatures {
        if self.edits.is_empty() {
            return next;
        }
        if next.edits.is_empty() {
            return self.clone();
        }
        let mut combined = Vec::with_capacity(self.edits.len() + next.edits.len());
        let (mut i, mut j) = (0, 0);
        while i < self.edits.len() && j < next.edits.len() {
            match self.edits[i].0.cmp(&next.edits[j].0) {
                std::cmp::Ordering::Less => {
                    combined.push(self.edits[i].clone());
                    i += 1;
                }
                std::cmp::Ordering::Greater => {
                    combined.push(next.edits[j].clone());
                    j += 1;
                }
                std::cmp::Ordering::Equal => {
                    combined.push(next.edits[j].clone());
                    i += 1;
                    j += 1;
                }
            }
        }
        combined.extend_from_slice(&self.edits[i..]);
        combined.extend_from_slice(&next.edits[j..]);
        let has_drops = combined.iter().any(|(_, edit)| matches!(edit, FeatureEdit::Dropped));
        TransformedFeatures { edits: combined, has_drops }
    }
}

impl Wire for TransformedFeatures {
    fn write(&self, w: &mut Writer<'_>) {
        self.edits.write(w);
    }

    fn read(r: &mut Reader<'_>) -> Option<Self> {
        let edits = Vec::<(u32, FeatureEdit)>::read(r)?;
        Some(TransformedFeatures::from_edits(edits))
    }
}

/// Sparse edit collector passed to [`FeatureTransformer::transform`].
#[derive(Default)]
pub struct TransformEdits {
    feature_count: usize,
    edits: Vec<(u32, FeatureEdit)>,
}

impl TransformEdits {
    fn new(feature_count: usize) -> Self {
        Self { feature_count, edits: Vec::new() }
    }

    /// Removes target feature `index` (in `0..feature_count`).
    pub fn drop_feature(&mut self, index: usize) -> Result<(), Error> {
        if index >= self.feature_count {
            return Err(Error::invalid_argument(format!(
                "feature index {index} out of range (count {})",
                self.feature_count
            )));
        }
        if let Ok(idx) = u32::try_from(index) {
            self.edits.push((idx, FeatureEdit::Dropped));
        }
        Ok(())
    }

    /// Replaces the geometry of target feature `index`. Empty `rings` drops it.
    pub fn replace_geometry(
        &mut self,
        index: usize,
        feature_type: FeatureType,
        rings: GeometryCollection,
    ) -> Result<(), Error> {
        if index >= self.feature_count {
            return Err(Error::invalid_argument(format!(
                "feature index {index} out of range (count {})",
                self.feature_count
            )));
        }
        if let Ok(idx) = u32::try_from(index) {
            if rings.is_empty() || feature_type == FeatureType::Unknown {
                self.edits.push((idx, FeatureEdit::Dropped));
            } else {
                self.edits.push((idx, FeatureEdit::Geometry { feature_type, rings }));
            }
        }
        Ok(())
    }

    fn finish(self) -> TransformedFeatures {
        TransformedFeatures::from_edits(self.edits)
    }
}

/// Computes `[min_x, min_y, max_x, max_y]` of `geometry`, or `None` if empty.
#[must_use]
pub(crate) fn geometry_bounds(geometry: &GeometryCollection) -> Option<[i16; 4]> {
    let mut points = geometry.iter().flatten();
    let first = *points.next()?;
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (first.x, first.y, first.x, first.y);
    for p in points {
        min_x = min_x.min(p.x);
        min_y = min_y.min(p.y);
        max_x = max_x.max(p.x);
        max_y = max_y.max(p.y);
    }
    Some([min_x, min_y, max_x, max_y])
}

/// Active decoded feature cache for [`TransformContext`].
struct LoadedFeature {
    geometry: GeometryCollection,
}

/// Tile-worker read context passed to [`FeatureTransformer::transform`].
pub struct TransformContext<'a> {
    tile_id: OverscaledTileID,
    config: &'a [u8],
    target_layer: &'a TileLayer<'a>,
    prior_edits: Option<&'a TransformedFeatures>,
    aux_layer: Option<&'a TileLayer<'a>>,
    aux_indices: &'a [usize],
    loaded_target: Option<LoadedFeature>,
    loaded_aux: Option<LoadedFeature>,
}

impl<'a> TransformContext<'a> {
    #[must_use]
    pub fn tile_id(&self) -> OverscaledTileID {
        self.tile_id
    }

    #[must_use]
    pub fn zoom(&self) -> f64 {
        f64::from(self.tile_id.overscaled_z)
    }

    #[must_use]
    pub fn config(&self) -> &'a [u8] {
        self.config
    }

    #[must_use]
    pub fn feature_count(&self) -> usize {
        self.target_layer.len()
    }

    pub fn load_feature(&mut self, index: usize) -> Result<TransformFeatureMeta, Error> {
        if index >= self.target_layer.len() {
            return Err(Error::invalid_argument(format!(
                "target feature index {index} out of range (count {})",
                self.target_layer.len()
            )));
        }
        if let Some(edit) = self.prior_edits.and_then(|edits| edits.get(index)) {
            return match edit {
                FeatureEdit::Dropped => {
                    self.loaded_target = Some(LoadedFeature { geometry: GeometryCollection::default() });
                    Ok(TransformFeatureMeta {
                        feature_index: index,
                        feature_type: FeatureType::Unknown,
                        ring_count: 0,
                        id: Identifier::Null,
                        bounds: None,
                    })
                }
                FeatureEdit::Geometry { feature_type, rings } => {
                    let feature = self.target_layer.feature(index)?;
                    let meta = TransformFeatureMeta {
                        feature_index: index,
                        feature_type: *feature_type,
                        ring_count: rings.len(),
                        id: feature.id(),
                        bounds: geometry_bounds(rings),
                    };
                    self.loaded_target = Some(LoadedFeature { geometry: rings.clone() });
                    Ok(meta)
                }
            };
        }
        let feature = self.target_layer.feature(index)?;
        let geometry = feature.geometry()?.into_owned();
        let meta = TransformFeatureMeta {
            feature_index: index,
            feature_type: feature.feature_type(),
            ring_count: geometry.len(),
            id: feature.id(),
            bounds: geometry_bounds(&geometry),
        };
        self.loaded_target = Some(LoadedFeature { geometry });
        Ok(meta)
    }

    #[must_use]
    pub fn feature_ring(&self, ring_index: usize) -> Option<&[Point<i16>]> {
        self.loaded_target.as_ref()?.geometry.get(ring_index).map(Vec::as_slice)
    }

    #[must_use]
    pub fn aux_feature_count(&self) -> usize {
        self.aux_indices.len()
    }

    pub fn load_aux_feature(&mut self, index: usize) -> Result<TransformFeatureMeta, Error> {
        let Some(&orig_index) = self.aux_indices.get(index) else {
            return Err(Error::invalid_argument(format!(
                "auxiliary feature index {index} out of range (count {})",
                self.aux_indices.len()
            )));
        };
        let Some(aux_layer) = self.aux_layer else {
            return Err(Error::invalid_state("auxiliary layer missing"));
        };
        let feature = aux_layer.feature(orig_index)?;
        let geometry = feature.geometry()?.into_owned();
        let meta = TransformFeatureMeta {
            feature_index: orig_index,
            feature_type: feature.feature_type(),
            ring_count: geometry.len(),
            id: feature.id(),
            bounds: geometry_bounds(&geometry),
        };
        self.loaded_aux = Some(LoadedFeature { geometry });
        Ok(meta)
    }

    #[must_use]
    pub fn aux_feature_ring(&self, ring_index: usize) -> Option<&[Point<i16>]> {
        self.loaded_aux.as_ref()?.geometry.get(ring_index).map(Vec::as_slice)
    }
}

/// Engine-side feature transform hook registered on
/// [`crate::RegistryBuilder::add_feature_transform`].
pub trait FeatureTransformer: Send + Sync {
    /// Unique transform name (e.g. `"org.maplibre.mlnrs.plugin.clip"`).
    fn name(&self) -> &str;

    /// Render thread, per style version: attach transforms to target layers.
    fn plan(&self, style: &Style, plan: &mut TransformPlanner);

    /// Tile worker: transform a target layer's features for one tile.
    fn transform(&self, cx: &mut TransformContext<'_>, out: &mut TransformEdits) -> Result<(), Error>;
}

/// Collector passed to [`FeatureTransformer::plan`].
#[derive(Default)]
pub struct TransformPlanner {
    attachments: Vec<RawAttachment>,
}

struct RawAttachment {
    target_layer: String,
    aux: OwnedAuxRef,
    config: Arc<[u8]>,
    empty_aux: EmptyAuxBehavior,
}

enum OwnedAuxRef {
    None,
    Layer(String),
    Source { source: String, source_layer: String },
}

impl TransformPlanner {
    /// Attaches the currently planning transformer to `target_layer`.
    pub fn attach(&mut self, target_layer: &str, aux: AuxRef<'_>, config: &[u8], empty_aux: EmptyAuxBehavior) {
        let aux = match aux {
            AuxRef::None => OwnedAuxRef::None,
            AuxRef::Layer(id) => OwnedAuxRef::Layer(id.to_owned()),
            AuxRef::Source { source, source_layer } => {
                OwnedAuxRef::Source { source: source.to_owned(), source_layer: source_layer.to_owned() }
            }
        };
        self.attachments.push(RawAttachment {
            target_layer: target_layer.to_owned(),
            aux,
            config: Arc::from(config),
            empty_aux,
        });
    }
}

/// Resolved auxiliary input for a planned transform, by style source ID.
#[derive(Clone)]
struct PlannedAux {
    source_id: String,
    source_layer: String,
    filter: Option<Arc<Filter>>,
    /// Style-layer `[minzoom, maxzoom)` range for [`TransformAux::Layer`];
    /// `None` for direct [`TransformAux::Source`] references.
    zoom_range: Option<(f64, f64)>,
}

/// One validated transform attachment produced by [`TransformPlanning::of`].
#[derive(Clone)]
struct PlannedTransform {
    transformer: Arc<dyn FeatureTransformer>,
    config: Arc<[u8]>,
    empty_aux: EmptyAuxBehavior,
    aux: Option<PlannedAux>,
}

/// All validated transform attachments for one version of a [`Style`].
#[derive(Clone, Default)]
pub(crate) struct TransformPlanning {
    /// By target layer ID, its ordered transform chain.
    by_layer: HashMap<String, Vec<PlannedTransform>>,
    /// By target source ID, the distinct auxiliary source IDs it depends on
    /// (excluding itself).
    aux_sources_by_target: HashMap<String, Vec<String>>,
    /// Distinct auxiliary source IDs referenced by any active attachment.
    all_aux_sources: VecSet<String>,
    /// Incompatible `(target_source, aux_source)` pairs already warned about
    /// for this style version.
    warned_incompatible: VecSet<(String, String)>,
}

/// Whether a transform auxiliary layer with `[min_zoom, max_zoom)` is active at
/// camera `zoom`, matching [`RenderLayer::supports_zoom`](crate::layer::render_layer::RenderLayer::supports_zoom).
fn supports_zoom(min_zoom: f64, max_zoom: f64, zoom: f64) -> bool {
    let zoom_or_zero = if zoom < 0.0 { 0.0 } else { zoom };
    min_zoom <= zoom_or_zero && zoom < max_zoom
}

impl TransformPlanning {
    /// Runs every registered `transformer`'s [`FeatureTransformer::plan`] on
    /// `style` and validates each attachment.
    pub(crate) fn of(transformers: &[Arc<dyn FeatureTransformer>], style: &Style) -> Self {
        let mut planning = TransformPlanning::default();
        if transformers.is_empty() {
            return planning;
        }
        for transformer in transformers {
            let mut collector = TransformPlanner::default();
            transformer.plan(style, &mut collector);
            for raw in collector.attachments {
                let Some(target) = style.layer(&raw.target_layer) else {
                    tracing::warn!(
                        target: log_target::STYLE,
                        transform = transformer.name(),
                        layer_id = raw.target_layer,
                        "Feature transform ignored: target layer does not exist"
                    );
                    continue;
                };
                let target_base = target.style().base();
                if target.style().info().source != SourceKind::Geometry {
                    tracing::warn!(
                        target: log_target::STYLE,
                        transform = transformer.name(),
                        layer_id = raw.target_layer,
                        "Feature transform ignored: target layer is not a geometry layer"
                    );
                    continue;
                }
                let target_source_id = target_base.source.clone();
                if target_source_id.is_empty() {
                    continue;
                }

                let aux = match raw.aux {
                    OwnedAuxRef::None => None,
                    OwnedAuxRef::Layer(aux_layer_id) => {
                        if aux_layer_id == raw.target_layer {
                            tracing::warn!(
                                target: log_target::STYLE,
                                transform = transformer.name(),
                                layer_id = raw.target_layer,
                                "Feature transform ignored: layer cannot transform itself"
                            );
                            continue;
                        }
                        let Some(aux_layer) = style.layer(&aux_layer_id) else {
                            tracing::warn!(
                                target: log_target::STYLE,
                                transform = transformer.name(),
                                layer_id = raw.target_layer,
                                aux_layer_id,
                                "Feature transform ignored: auxiliary layer does not exist"
                            );
                            continue;
                        };
                        let aux_style = aux_layer.style();
                        if aux_style.info().source != SourceKind::Geometry {
                            tracing::warn!(
                                target: log_target::STYLE,
                                transform = transformer.name(),
                                layer_id = raw.target_layer,
                                aux_layer_id,
                                "Feature transform ignored: auxiliary layer is not a geometry layer"
                            );
                            continue;
                        }
                        let aux_base = aux_style.base();
                        if aux_base.visibility == VisibilityType::None {
                            continue;
                        }
                        if aux_base.source.is_empty() || style.source(&aux_base.source).is_none() {
                            continue;
                        }
                        let filter = aux_base.filter.expression.is_some().then(|| Arc::new(aux_base.filter.clone()));
                        Some(PlannedAux {
                            source_id: aux_base.source.clone(),
                            source_layer: aux_base.source_layer.clone(),
                            filter,
                            zoom_range: Some((aux_base.min_zoom, aux_base.max_zoom)),
                        })
                    }
                    OwnedAuxRef::Source { source, source_layer } => {
                        let Some(src) = style.source(&source) else {
                            tracing::warn!(
                                target: log_target::STYLE,
                                transform = transformer.name(),
                                layer_id = raw.target_layer,
                                source,
                                "Feature transform ignored: auxiliary source does not exist"
                            );
                            continue;
                        };
                        if src.info().layer_kind != SourceKind::Geometry {
                            tracing::warn!(
                                target: log_target::STYLE,
                                transform = transformer.name(),
                                layer_id = raw.target_layer,
                                source,
                                "Feature transform ignored: auxiliary source is not a geometry source"
                            );
                            continue;
                        }
                        Some(PlannedAux { source_id: source, source_layer, filter: None, zoom_range: None })
                    }
                };

                if let Some(aux_ref) = &aux
                    && aux_ref.source_id != target_source_id
                {
                    let deps = planning.aux_sources_by_target.entry(target_source_id).or_default();
                    if !deps.iter().any(|id| id == &aux_ref.source_id) {
                        deps.push(aux_ref.source_id.clone());
                    }
                    planning.all_aux_sources.insert(aux_ref.source_id.clone());
                }

                planning.by_layer.entry(raw.target_layer).or_default().push(PlannedTransform {
                    transformer: Arc::clone(transformer),
                    config: raw.config,
                    empty_aux: raw.empty_aux,
                    aux,
                });
            }
        }
        planning
    }

    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.by_layer.is_empty()
    }

    /// Whether `source_id` is read as an external auxiliary source by at least
    /// one active transform.
    #[must_use]
    pub(crate) fn is_aux_source(&self, source_id: &str) -> bool {
        self.all_aux_sources.contains(source_id)
    }

    /// External auxiliary source IDs depended on by `target_source_id`.
    pub(crate) fn aux_sources_for(&self, target_source_id: &str) -> &[String] {
        self.aux_sources_by_target.get(target_source_id).map_or(&[], Vec::as_slice)
    }

    /// Whether any auxiliary layer filter attached to `layers` of a target
    /// source depends on a changed global-state key or invalidated host
    /// function.
    pub(crate) fn aux_filter_needs_relayout(
        &self,
        layers: &[Arc<dyn ErasedEvaluatedLayer>],
        global_state_changed: bool,
        changed_global_state_keys: Option<&VecSet<String>>,
        host_changed: bool,
        invalidated_host_functions: Option<&VecSet<String>>,
    ) -> bool {
        if !global_state_changed && !host_changed {
            return false;
        }
        for layer in layers {
            let Some(planned) = self.by_layer.get(&layer.style().base().id) else { continue };
            for item in planned {
                let Some(filter) = item.aux.as_ref().and_then(|a| a.filter.as_deref()) else { continue };
                let Some(expr) = &filter.expression else { continue };
                let deps = expr.dependencies();
                if global_state_changed && deps.intersects(Dependency::GLOBAL_STATE) {
                    if changed_global_state_keys.is_none() {
                        return true;
                    }
                    let mut refs = VecSet::new();
                    collect_global_state_refs(expr.as_ref(), &mut refs);
                    if mln_style::expression::global_state_refs_intersect(Some(&refs), changed_global_state_keys) {
                        return true;
                    }
                }
                if host_changed && deps.intersects(Dependency::HOST) {
                    if invalidated_host_functions.is_none() {
                        return true;
                    }
                    let mut refs = VecSet::new();
                    collect_host_function_refs(expr.as_ref(), &mut refs);
                    if host_function_refs_intersect(Some(&refs), invalidated_host_functions) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Resolves the active transform attachments for `layers` (all belonging to
    /// `target_source_id` / `target_source_key`) at camera `zoom`, translating
    /// source IDs to [`SourceKey`]s and rejecting incompatible zoom pairings
    /// where an external auxiliary source's minimum tile zoom exceeds the
    /// target source's maximum tile zoom.
    pub(crate) fn for_source(
        &mut self,
        target_source_id: &str,
        target_source_key: SourceKey,
        target_max_zoom: Option<u8>,
        zoom: f64,
        layers: &[Arc<dyn ErasedEvaluatedLayer>],
        aux_source: impl Fn(&str) -> Option<(SourceKey, Option<u8>)>,
    ) -> SourceTransforms {
        if self.by_layer.is_empty() {
            return SourceTransforms::default();
        }
        let mut by_layer: VecMap<String, Arc<[AttachedTransform]>> = VecMap::new();
        let mut external_aux: Vec<SourceKey> = Vec::new();
        let mut runs_on_empty_aux: Vec<SourceKey> = Vec::new();
        for layer in layers {
            let layer_id = &layer.style().base().id;
            let Some(planned) = self.by_layer.get(layer_id) else { continue };
            let mut chain = Vec::with_capacity(planned.len());
            for item in planned {
                let aux = match &item.aux {
                    None => None,
                    Some(aux) => {
                        if let Some((min_zoom, max_zoom)) = aux.zoom_range
                            && !supports_zoom(min_zoom, max_zoom, zoom)
                        {
                            continue;
                        }
                        let Some((key, aux_min_zoom)) = aux_source(&aux.source_id) else { continue };
                        if key != target_source_key {
                            if let (Some(target_max), Some(aux_min)) = (target_max_zoom, aux_min_zoom)
                                && aux_min > target_max
                            {
                                let pair = (target_source_id.to_owned(), aux.source_id.clone());
                                if self.warned_incompatible.insert(pair) {
                                    tracing::warn!(
                                        target: log_target::STYLE,
                                        transform = item.transformer.name(),
                                        layer_id = layer_id.as_str(),
                                        target_source = target_source_id,
                                        target_max_zoom = target_max,
                                        aux_source = aux.source_id.as_str(),
                                        aux_min_zoom = aux_min,
                                        "Feature transform ignored: auxiliary source minzoom exceeds target source maxzoom"
                                    );
                                }
                                continue;
                            }
                            if !external_aux.contains(&key) {
                                external_aux.push(key);
                            }
                            if item.empty_aux == EmptyAuxBehavior::Run && !runs_on_empty_aux.contains(&key) {
                                runs_on_empty_aux.push(key);
                            }
                        }
                        Some(AttachedAux {
                            source: key,
                            source_layer: aux.source_layer.clone(),
                            filter: aux.filter.clone(),
                        })
                    }
                };
                chain.push(AttachedTransform {
                    transformer: Arc::clone(&item.transformer),
                    config: Arc::clone(&item.config),
                    empty_aux: item.empty_aux,
                    aux,
                });
            }
            if !chain.is_empty() {
                by_layer.insert(layer_id.clone(), Arc::from(chain));
            }
        }
        SourceTransforms { by_layer, external_aux, runs_on_empty_aux }
    }
}

/// Wire-serializable auxiliary input on an [`AttachedTransform`].
#[derive(Clone)]
pub(crate) struct AttachedAux {
    pub(crate) source: SourceKey,
    pub(crate) source_layer: String,
    pub(crate) filter: Option<Arc<Filter>>,
}

impl PartialEq for AttachedAux {
    fn eq(&self, other: &Self) -> bool {
        if self.source != other.source || self.source_layer != other.source_layer {
            return false;
        }
        match (&self.filter, &other.filter) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                Arc::ptr_eq(a, b)
                    || match (&a.expression, &b.expression) {
                        (None, None) => true,
                        (Some(ea), Some(eb)) => Arc::ptr_eq(ea, eb) || **ea == **eb,
                        _ => false,
                    }
            }
            _ => false,
        }
    }
}

impl Eq for AttachedAux {}

impl Hash for AttachedAux {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.source.hash(state);
        self.source_layer.hash(state);
        self.filter.as_ref().map(|f| f.expression_hash()).hash(state);
    }
}

impl Wire for AttachedAux {
    fn write(&self, w: &mut Writer<'_>) {
        self.source.write(w);
        self.source_layer.write(w);
        match &self.filter {
            None => w.push(0),
            Some(filter) => {
                w.push(1);
                filter.write(w);
            }
        }
    }

    fn read(r: &mut Reader<'_>) -> Option<Self> {
        Some(AttachedAux {
            source: SourceKey::read(r)?,
            source_layer: String::read(r)?,
            filter: Option::<Filter>::read(r)?.map(Arc::new),
        })
    }
}

/// One resolved transform attached to a layer in a [`SourceStyle`](crate::worker::job::SourceStyle).
#[derive(Clone)]
pub(crate) struct AttachedTransform {
    pub(crate) transformer: Arc<dyn FeatureTransformer>,
    pub(crate) config: Arc<[u8]>,
    pub(crate) empty_aux: EmptyAuxBehavior,
    pub(crate) aux: Option<AttachedAux>,
}

impl PartialEq for AttachedTransform {
    fn eq(&self, other: &Self) -> bool {
        self.transformer.name() == other.transformer.name()
            && *self.config == *other.config
            && self.empty_aux == other.empty_aux
            && self.aux == other.aux
    }
}

impl Eq for AttachedTransform {}

impl Hash for AttachedTransform {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.transformer.name().hash(state);
        self.config.hash(state);
        self.empty_aux.hash(state);
        self.aux.hash(state);
    }
}

impl Wire for AttachedTransform {
    fn write(&self, w: &mut Writer<'_>) {
        mln_wire::write_str(w, self.transformer.name());
        self.config.len().write(w);
        w.extend_from_slice(&self.config);
        self.empty_aux.write(w);
        self.aux.write(w);
    }

    fn read(r: &mut Reader<'_>) -> Option<Self> {
        let name = mln_wire::read_str(r)?;
        let Some(registry) = r.context::<Registry>() else {
            return r.fail("a feature transform without a registry to resolve it against");
        };
        let Some(transformer) = registry.feature_transform(name) else {
            return r.fail("unknown feature transform");
        };
        let len = r.length()?;
        let config = Arc::from(r.take(len)?);
        let empty_aux = EmptyAuxBehavior::read(r)?;
        let aux = Option::<AttachedAux>::read(r)?;
        Some(AttachedTransform { transformer, config, empty_aux, aux })
    }
}

/// All transforms attached to a source's layers in one [`SourceStyle`](crate::worker::job::SourceStyle).
#[derive(Clone, Default, PartialEq, Eq)]
pub(crate) struct SourceTransforms {
    pub(crate) by_layer: VecMap<String, Arc<[AttachedTransform]>>,
    /// Distinct external auxiliary [`SourceKey`]s referenced by `by_layer`.
    pub(crate) external_aux: Vec<SourceKey>,
    /// Subset of `external_aux` that have at least one [`EmptyAuxBehavior::Run`] attachment.
    pub(crate) runs_on_empty_aux: Vec<SourceKey>,
}

impl SourceTransforms {
    #[must_use]
    pub(crate) fn has_external_aux(&self) -> bool {
        !self.external_aux.is_empty()
    }

    #[must_use]
    pub(crate) fn for_layer(&self, layer_id: &str) -> Option<&Arc<[AttachedTransform]>> {
        self.by_layer.get(layer_id)
    }

    #[must_use]
    pub(crate) fn runs_on_empty_aux(&self, source: SourceKey) -> bool {
        self.runs_on_empty_aux.contains(&source)
    }
}

impl Wire for SourceTransforms {
    fn write(&self, w: &mut Writer<'_>) {
        self.by_layer.len().write(w);
        for (layer_id, chain) in &self.by_layer {
            layer_id.write(w);
            chain.len().write(w);
            for item in chain.iter() {
                item.write(w);
            }
        }
        self.external_aux.write(w);
        self.runs_on_empty_aux.write(w);
    }

    fn read(r: &mut Reader<'_>) -> Option<Self> {
        let len = r.length()?;
        let mut by_layer = VecMap::new();
        for _ in 0..len {
            let layer_id = String::read(r)?;
            let chain_len = r.length()?;
            let mut chain = Vec::with_capacity(chain_len);
            for _ in 0..chain_len {
                chain.push(AttachedTransform::read(r)?);
            }
            by_layer.insert(layer_id, Arc::from(chain));
        }
        let external_aux = Vec::<SourceKey>::read(r)?;
        let runs_on_empty_aux = Vec::<SourceKey>::read(r)?;
        Some(SourceTransforms { by_layer, external_aux, runs_on_empty_aux })
    }
}

/// Tile-scoped inputs shared by every transform in a chain.
pub(crate) struct TransformChainInput<'a> {
    pub(crate) tile_id: OverscaledTileID,
    pub(crate) primary_source: SourceKey,
    pub(crate) primary_data: &'a TileData,
    pub(crate) aux_tiles: &'a [(SourceKey, Option<TileData>)],
    pub(crate) global_state: Option<&'a GlobalStateMap>,
    pub(crate) world: &'a WorldMapping,
}

/// Runs `chain` over `base_layer` for tile `input.tile_id`, returning
/// `Some(edits)` when at least one feature was modified or dropped.
pub(crate) fn run_transform_chain(
    chain: &[AttachedTransform],
    base_layer: &TileLayer<'_>,
    input: &TransformChainInput<'_>,
) -> Result<Option<Arc<TransformedFeatures>>, Error> {
    let tile_id = input.tile_id;
    let zoom = f64::from(tile_id.overscaled_z);
    let mut accumulated: Option<Arc<TransformedFeatures>> = None;

    for attached in chain {
        let aux_data: Option<&TileData>;
        let aux_layer_owned: Option<TileLayer<'_>>;
        let mut aux_indices: Vec<usize> = Vec::new();

        if let Some(aux) = &attached.aux {
            aux_data = if aux.source == input.primary_source {
                Some(input.primary_data)
            } else {
                input.aux_tiles.iter().find(|(key, _)| *key == aux.source).and_then(|(_, data)| data.as_ref())
            };
            aux_layer_owned = match aux_data {
                Some(data) => data.layer(&aux.source_layer)?,
                None => None,
            };
            if let Some(aux_layer) = &aux_layer_owned {
                let filter_ctx = EvaluationContext::new(zoom)
                    .with_canonical_tile_id(Some(&tile_id.canonical))
                    .with_world(Some(input.world))
                    .with_global_state(input.global_state);
                for i in 0..aux_layer.len() {
                    if let Some(filter) = &aux.filter {
                        let feature = aux_layer.feature(i)?;
                        if !filter.evaluate(&EvaluationContext { feature: Some(&feature), ..filter_ctx }) {
                            continue;
                        }
                    }
                    aux_indices.push(i);
                }
            }
            if aux_indices.is_empty() && attached.empty_aux == EmptyAuxBehavior::PassThrough {
                continue;
            }
        } else {
            aux_layer_owned = None;
        }

        let mut cx = TransformContext {
            tile_id,
            config: &attached.config,
            target_layer: base_layer,
            prior_edits: accumulated.as_deref(),
            aux_layer: aux_layer_owned.as_ref(),
            aux_indices: &aux_indices,
            loaded_target: None,
            loaded_aux: None,
        };
        let mut out = TransformEdits::new(base_layer.len());
        let name = attached.transformer.name();
        let outcome = panic::catch(|| attached.transformer.transform(&mut cx, &mut out))
            .unwrap_or_else(|message| Err(Error::failed(format!("feature transform '{name}' panicked: {message}"))));
        outcome?;

        let step = out.finish();
        if !step.is_empty() {
            accumulated = Some(Arc::new(match &accumulated {
                Some(prev) => prev.merge(step),
                None => step,
            }));
        }
    }

    Ok(accumulated)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RegistryBuilder;

    struct DummyTransform(&'static str);

    impl FeatureTransformer for DummyTransform {
        fn name(&self) -> &str {
            self.0
        }

        fn plan(&self, _style: &Style, _plan: &mut TransformPlanner) {}

        fn transform(&self, _cx: &mut TransformContext<'_>, _out: &mut TransformEdits) -> Result<(), Error> {
            Ok(())
        }
    }

    #[test]
    fn transformed_features_and_source_transforms_round_trip_over_wire() {
        let edits = TransformedFeatures::from_edits(vec![
            (5, FeatureEdit::Dropped),
            (
                2,
                FeatureEdit::Geometry {
                    feature_type: FeatureType::Polygon,
                    rings: GeometryCollection::from(vec![vec![
                        Point::new(0, 0),
                        Point::new(100, 0),
                        Point::new(100, 100),
                        Point::new(0, 0),
                    ]]),
                },
            ),
            (5, FeatureEdit::Dropped), // duplicate index deduplicates cleanly
        ]);
        let bytes = mln_wire::to_vec(&edits).unwrap();
        let decoded: TransformedFeatures = mln_wire::from_slice(&bytes).unwrap();
        assert_eq!(decoded, edits);
        assert!(decoded.is_dropped(5));
        assert!(!decoded.is_dropped(2));

        let mut builder = RegistryBuilder::new();
        builder.add_arc_feature_transform(Arc::new(DummyTransform("test.wire"))).unwrap();
        let registry = builder.build();

        let mut by_layer = VecMap::new();
        by_layer.insert(
            "buildings".to_owned(),
            Arc::from([AttachedTransform {
                transformer: registry.feature_transform("test.wire").unwrap(),
                config: Arc::from([1u8, 2, 3]),
                empty_aux: EmptyAuxBehavior::Run,
                aux: Some(AttachedAux { source: SourceKey(7), source_layer: "clip".to_owned(), filter: None }),
            }]),
        );
        let source_transforms =
            SourceTransforms { by_layer, external_aux: vec![SourceKey(7)], runs_on_empty_aux: vec![SourceKey(7)] };
        let wire_bytes = mln_wire::to_vec_in(&source_transforms, &*registry).unwrap();
        let round_tripped: SourceTransforms = mln_wire::from_slice_in(&wire_bytes, &*registry).unwrap();
        assert!(round_tripped == source_transforms);
    }
}
