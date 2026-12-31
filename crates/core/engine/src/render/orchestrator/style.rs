// Style diffing, layer/source evaluation, tile updates, and placement.

use std::sync::Arc;
use std::time::Duration;

use mln_style::collections::VecSet;
use mln_style::constants::DEFAULT_TRANSITION_DURATION;
use mln_style::diff::{ItemChanges, LayerChange, LayerChanges};
use mln_style::expression::{Dependency, GlobalStateMap, host_function_refs_intersect};
use mln_style::hash::{HashMap, HashSet};
use mln_style::image::StyleImage;
use mln_style::layer::{ErasedLayerStyle, SourceKind};
use mln_style::range::Range;
use mln_style::time::Instant;
use mln_style::{
    GlobalStateChange, HostTransitionSettings, Layer, LayerList, PropertyEvaluationParameters, PropertyTransition,
    Source, Style, TransitionParameters, layer,
};
use smallvec::SmallVec;

use super::{RenderOrchestrator, SourceContents, render_source_in};
use crate::layer::feature_transform::SourceTransforms;
use crate::layer::layer_drawing::ChangedBuckets;
use crate::layer::render_layer::{FrameSourceTiles, LayerUpdateParameters, RenderLayer, SceneGeometry};
use crate::map::MapMode;
use crate::render::events::Repaint;
use crate::render::frame::Frame;
use crate::render::paint_parameters::TransformParameters;
use crate::render::update_parameters::{HostExpressionEpochs, UpdateParameters};
use crate::source::render_source::{self, RenderSource, RenderTileParameters, TileOrder};
use crate::tile::DataTileID;
use crate::tile_store::tile_parameters::TileParameters;
use crate::worker::job::SourceKey;
use crate::{Registry, log_target};

/// The keys whose values differ between two global state snapshots. Values
/// of unchanged keys are copied verbatim between snapshots, so exact
/// equality is sufficient here.
fn diff_global_state_keys(previous: &GlobalStateMap, current: &GlobalStateMap) -> VecSet<String> {
    let mut keys = VecSet::new();
    for (key, value) in current {
        match previous.get(key) {
            Some(prev) if prev == value => {}
            _ => {
                keys.insert(key.clone());
            }
        }
    }
    for key in previous.keys() {
        if !current.contains_key(key) {
            keys.insert(key.clone());
        }
    }
    keys
}

fn ptr_eq_option<T: ?Sized>(a: Option<&Arc<T>>, b: Option<&Arc<T>>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        _ => false,
    }
}

/// Whether `layer` is visible and within its zoom range at `zoom`.
fn is_visible_at(layer: &dyn RenderLayer, zoom: f64) -> bool {
    layer.base().style.base().visibility != mln_style::types::VisibilityType::None && layer.supports_zoom(zoom)
}

/// The render layer of the layer `style`, from its type in `registry`. A
/// type that the registry lacks breaks the contract that a map and its
/// renderer register alike; the layer isn't drawn.
fn create_render_layer(registry: &Registry, style: &Arc<dyn ErasedLayerStyle>) -> Option<Box<dyn RenderLayer>> {
    let name = style.type_name();
    let render_layer = registry.layer_type(name).and_then(|layer_type| layer_type.create_render_layer(style));
    debug_assert!(render_layer.is_some(), "the renderer's registry has no layer type '{name}'");
    if render_layer.is_none() {
        tracing::error!(target: log_target::RENDER, name, "No render layer for the layer type");
    }
    render_layer
}

/// How an update evaluates and transitions the layers, the light and the
/// sky.
pub(super) struct FrameClock {
    /// Whether the map is continuous; a still image doesn't transition.
    pub(super) continuous: bool,
    zoom_changed: bool,
    camera_changed: bool,
    host_changed: bool,
    /// Host-dependent function names invalidated in this update, or `None` for all.
    invalidated_host_functions: Option<Arc<VecSet<String>>>,
    global_state_changed: bool,
    /// The global state keys whose values changed, if the update knows them.
    changed_global_state_keys: Option<Arc<VecSet<String>>>,
    /// How a layer added in this update transitions: from nothing.
    added_layer_transition: TransitionParameters,
    /// How a changed layer, light or sky transitions.
    transition: TransitionParameters,
    /// How the values that read a changed global state key transition,
    /// where nothing else changed.
    global_state_transition: Option<TransitionParameters>,
    evaluation: PropertyEvaluationParameters,
}

/// Diffs two `HostExpressionEpochs` snapshots.
/// Returns `(changed, invalidated_names)` where `None` means all host functions.
fn diff_host_expression_epochs(
    previous: &HostExpressionEpochs,
    current: &HostExpressionEpochs,
) -> (bool, Option<Arc<VecSet<String>>>) {
    if previous.all != current.all {
        return (true, None);
    }
    let mut names = VecSet::new();
    for (name, epoch) in &current.by_name {
        if previous.by_name.get(name) != Some(epoch) {
            names.insert(name.clone());
        }
    }
    if names.is_empty() { (false, None) } else { (true, Some(Arc::new(names))) }
}

impl RenderOrchestrator {
    /// Ground-relative bounds in meters. Source vertex heights may be far
    /// outside the scene that needs detailed shadows.
    pub(super) fn content_elevation(&self, frame: &Frame) -> (Range<f32>, Range<f32>) {
        let mut content = Range::new(0.0_f32, 0.0_f32);
        let mut raised = content;
        for &index in &frame.layers {
            let layer = &*self.layers[index as usize];
            let evaluation = layer.base().evaluation;
            content.min = content.min.min(evaluation.min_elevation);
            content.max = content.max.max(evaluation.max_elevation);
            let (min, max) = layer.base().elevation_bounds;
            let bounds = if layer.geometry() == SceneGeometry::Raised { &mut raised } else { &mut content };
            bounds.min = bounds.min.min(min);
            bounds.max = bounds.max.max(max);
            if evaluation.min_elevation_from_buckets
                && let Some(source) = self
                    .layer_source_index
                    .get(index as usize)
                    .copied()
                    .flatten()
                    .and_then(|src| self.render_sources.get(src)?.as_ref())
                    .and_then(RenderSource::tiles)
                    .and_then(|key| self.tile_store.source(key))
            {
                let style = &*layer.base().style;
                let layer_id = style.base().id.as_str();
                for contents in source.cover().filter_map(|tile| tile.contents()) {
                    if let Some(bucket) = contents.bucket(style) {
                        content.min = content.min.min(bucket.min_elevation(layer_id));
                    }
                }
            }
        }
        (content, raised)
    }

    /// Brings the feature state of the enabled sources' tiles to the
    /// sources', recording the buckets it changes in `changed_buckets`, and
    /// computes their tiles' matrices for the frame. A source that a layer
    /// of the frame draws in [`TileOrder::ByY`] sorts its tiles so.
    pub(super) fn update_render_tiles(&mut self, frame: &mut Frame, changed_buckets: &mut ChangedBuckets) {
        let mut sorted_by_y: SmallVec<[usize; 4]> = SmallVec::new();
        for &index in &frame.layers {
            let index = index as usize;
            let layer = &*self.layers[index];
            if let Some(source_idx) = self.layer_source_index.get(index).copied().flatten()
                && layer.tile_order() == TileOrder::ByY
                && !sorted_by_y.contains(&source_idx)
            {
                sorted_by_y.push(source_idx);
            }
        }

        for render_source in self.render_sources.iter().flatten() {
            if render_source.is_enabled()
                && let Some((tiles, _)) = render_source.tiles().and_then(|key| self.tile_store.source_mut(key))
            {
                tiles.coalesce_feature_state(changed_buckets);
            }
        }

        let (content, raised) = self.content_elevation(frame);
        let min_elevation = content.min.min(raised.min);
        if min_elevation < 0.0 {
            let tile_projections = std::mem::take(&mut frame.transform.tile_projections);
            let view = frame.transform.view.with_min_content_elevation(f64::from(min_elevation));
            frame.transform = TransformParameters::new(&view);
            frame.transform.tile_projections = tile_projections;
            self.view = view;
        }

        for (source_idx, render_source) in self.render_sources.iter_mut().enumerate() {
            let Some(render_source) = render_source else { continue };
            if render_source.is_enabled() {
                render_source.update_render_tiles(
                    &mut self.tile_store,
                    &RenderTileParameters { transform: &frame.transform, sort_by_y: sorted_by_y.contains(&source_idx) },
                );
            } else {
                render_source.release_render_data();
            }
        }
    }

    /// Gives each layer of the frame its tiles, in the order it draws them,
    /// and the layers of the types that place to their participants.
    pub(super) fn update_layer_tiles(&mut self, update_parameters: &UpdateParameters, frame: &Frame) {
        let mut contents = SourceContents::default();
        self.found_tiles.clear();
        self.placements.begin_frame();
        let (tile_sources, images, atlas) = self.tile_store.split_for_update();
        let retain_offscreen = update_parameters.mode == MapMode::Continuous && self.tile_cache_enabled;
        for &index in &frame.layers {
            let index = index as usize;
            let source = self
                .layer_source_index
                .get(index)
                .copied()
                .flatten()
                .and_then(|src| Some((src, self.render_sources.get(src)?.as_ref()?)));
            let render_layer = &mut self.layers[index];
            let (source_contents, source_tiles) = contents.of_with_tiles(source, tile_sources);
            let source = source.map(|(_, source)| source);
            let occluders = source.map_or(&[][..], |source| source.clip_occluders(tile_sources));
            render_layer.update(&mut LayerUpdateParameters {
                view: &frame.transform.view,
                update_parameters,
                source,
                source_tiles,
                retain_offscreen,
                contents: source_contents,
                occluders,
                images,
                atlas,
                placements: &self.placements,
                found: &mut self.found_tiles,
            });
            if let Some(participant) = self.layer_placement.get(index).copied().flatten()
                && render_layer.found().is_none_or(|found| !found.is_empty())
            {
                let tiles = source.map(|source| {
                    FrameSourceTiles::new(source.render_tiles(), source_contents, &self.found_tiles, occluders)
                });
                self.placements.collect_for(
                    participant,
                    index,
                    &**render_layer,
                    tiles,
                    source.and_then(RenderSource::tiles),
                );
            }
        }
    }

    /// Advances the zoom history and the global state to the update's, and
    /// says how the update evaluates and transitions the layers.
    pub(super) fn advance_clock(&mut self, update_parameters: &UpdateParameters) -> FrameClock {
        let continuous = update_parameters.mode == MapMode::Continuous;
        if !continuous {
            // Reset zoom history state.
            self.zoom_history.first = true;
        }

        // A zoom crossing while nothing fades shows as ended.
        let crossed_at = update_parameters.time_point.filter(|_| update_parameters.fades);
        let zoom_changed = self.zoom_history.update(update_parameters.view.zoom(), crossed_at);

        let style = &update_parameters.style;
        let (style_transition, host_transition) = if continuous {
            (style.transition(), style.host_transition_settings())
        } else {
            (PropertyTransition::default(), HostTransitionSettings::default())
        };

        let transition_duration =
            style_transition.duration.unwrap_or(if continuous { DEFAULT_TRANSITION_DURATION } else { Duration::ZERO });

        let new_global_state = Some(Arc::clone(style.global_state()));
        let global_state_changed = !ptr_eq_option(self.global_state.as_ref(), new_global_state.as_ref());
        let mut changed_global_state_keys: Option<Arc<VecSet<String>>> = None;
        let mut global_state_change = None;
        if global_state_changed && let (Some(previous), Some(current)) = (&self.global_state, &new_global_state) {
            let changed_keys = Arc::new(diff_global_state_keys(previous, current));
            changed_global_state_keys = Some(Arc::clone(&changed_keys));
            global_state_change =
                Some(GlobalStateChange { prior_state: Arc::clone(previous), changed_keys, state_only: false });
        }
        self.global_state = new_global_state;

        // A layer added this frame has shown nothing yet, so a global-state
        // change leaves it nothing to transition from.
        let added_layer_transition = TransitionParameters {
            easing: host_transition.easing,
            ..TransitionParameters::new(update_parameters.time_point, style_transition)
        };
        let transition = TransitionParameters { global_state_change, ..added_layer_transition };

        // Transitions the values that read a changed global-state key, where
        // nothing else changed.
        let global_state_transition = transition.global_state_change.as_ref().map(|change| TransitionParameters {
            global_state_change: Some(GlobalStateChange { state_only: true, ..change.clone() }),
            ..transition.clone()
        });

        // Patterns cross-fade once the map fades, for its fade duration or
        // else the style's transitions'.
        let fade_duration = match update_parameters.fade_duration {
            _ if !continuous || !update_parameters.fades => Duration::ZERO,
            Some(fade_duration) => fade_duration,
            None => transition_duration,
        };
        self.cross_fade_duration = fade_duration;
        let camera = update_parameters.view.camera_context();
        let camera_changed = self.last_camera != Some(camera);
        self.last_camera = Some(camera);

        let (host_changed, invalidated_host_functions) =
            if Arc::ptr_eq(&self.host_expression_epochs, &update_parameters.host_expression_epochs) {
                (false, None)
            } else {
                let diff = diff_host_expression_epochs(
                    &self.host_expression_epochs,
                    &update_parameters.host_expression_epochs,
                );
                self.host_expression_epochs = Arc::clone(&update_parameters.host_expression_epochs);
                diff
            };

        let mut evaluation = PropertyEvaluationParameters::with_zoom_history(
            self.zoom_history,
            update_parameters.time_point,
            fade_duration,
        );
        evaluation.zoom_changed = zoom_changed;
        evaluation.camera = Some(camera);
        evaluation.camera_changed = camera_changed;
        evaluation.host_changed = host_changed;
        evaluation.invalidated_host_functions = invalidated_host_functions.clone();
        evaluation.global_state = self.global_state.clone();
        evaluation.global_state_changed = global_state_changed;
        evaluation.changed_global_state_keys = changed_global_state_keys.clone();

        FrameClock {
            continuous,
            zoom_changed,
            camera_changed,
            host_changed,
            invalidated_host_functions,
            global_state_changed,
            changed_global_state_keys,
            added_layer_transition,
            transition,
            global_state_transition,
            evaluation,
        }
    }

    /// Transitions and evaluates the light and the sky, keeping the running
    /// transitions of a sky that changes.
    pub(super) fn update_light_and_sky(&mut self, style: &Style, clock: &mut FrameClock) {
        let light_changed = !Arc::ptr_eq(&self.render_light.light, style.light());

        if light_changed {
            self.render_light.light = Arc::clone(style.light());
            self.render_light.transition(&clock.transition);
        } else if let Some(parameters) = &clock.global_state_transition {
            self.render_light.transition(parameters);
        }

        let light_deps = self.render_light.dependencies();
        if light_changed
            || (clock.zoom_changed && light_deps.intersects(Dependency::ZOOM))
            || (clock.camera_changed && light_deps.intersects(Dependency::CAMERA))
            || (clock.host_changed && light_deps.intersects(Dependency::HOST))
            || (clock.global_state_changed && light_deps.intersects(Dependency::GLOBAL_STATE))
            || self.render_light.has_transition()
        {
            clock.evaluation.layer_changed = light_changed;
            clock.evaluation.has_crossfade = false;
            self.render_light.evaluate(&clock.evaluation);
            self.draw_epochs.light = self.draw_epochs.light.wrapping_add(1);
        }

        let mut sky_changed = false;
        if let Some(sky) = style.sky() {
            match &mut self.render_sky {
                None => {
                    self.render_sky = Some(crate::render::sky::RenderSky::new(Arc::clone(sky)));
                    sky_changed = true;
                }
                Some(render_sky) if !Arc::ptr_eq(&render_sky.sky, sky) => {
                    render_sky.sky = Arc::clone(sky);
                    render_sky.transition(&clock.transition);
                    sky_changed = true;
                }
                Some(render_sky) => {
                    if let Some(parameters) = &clock.global_state_transition {
                        render_sky.transition(parameters);
                    }
                }
            }
        } else if self.render_sky.is_some() {
            self.render_sky = None;
            sky_changed = true;
        }

        if let Some(render_sky) = &mut self.render_sky {
            let sky_deps = render_sky.dependencies();
            if sky_changed
                || (clock.zoom_changed && sky_deps.intersects(Dependency::ZOOM))
                || (clock.camera_changed && sky_deps.intersects(Dependency::CAMERA))
                || (clock.host_changed && sky_deps.intersects(Dependency::HOST))
                || (clock.global_state_changed && sky_deps.intersects(Dependency::GLOBAL_STATE))
                || render_sky.has_transition()
            {
                clock.evaluation.layer_changed = sky_changed;
                clock.evaluation.has_crossfade = false;
                render_sky.evaluate(&clock.evaluation);
            }
        }
    }

    /// Adding or removing an image changes the layout of the tiles whose
    /// dependencies name it, and updating one does when more than its pixels
    /// change. An update of the same size patches its atlas bins.
    pub(super) fn apply_image_diff(&mut self, image_diff: &ItemChanges<Arc<StyleImage>>, sprite_loaded: bool) {
        let images = self.tile_store.images_mut();
        images.begin_update();
        let mut relayout_images: HashSet<String> = HashSet::default();
        for id in image_diff.removed.keys() {
            images.remove_image(id);
            relayout_images.insert(id.clone());
        }
        for image in image_diff.added.values() {
            images.add_image(Arc::clone(image));
            relayout_images.insert(image.id.clone());
        }
        let mut patched = Vec::new();
        for image in image_diff.changed.values() {
            if images.update_image(Arc::clone(image)) {
                relayout_images.insert(image.id.clone());
            }
            patched.push(Arc::clone(image));
        }
        images.set_loaded(sprite_loaded);
        for image in patched {
            self.tile_store.atlas().patch_image(&image);
        }
        if !relayout_images.is_empty() {
            self.tile_store.images_changed(&relayout_images);
        }
    }

    /// Makes, removes and restyles the render layers for the layers that
    /// changed, and puts them in the style's order.
    pub(super) fn apply_layer_changes(&mut self, layer_changes: &LayerChanges, layers: &LayerList, clock: &FrameClock) {
        let new_layers = layers.as_slice();
        if layer_changes.order_changed {
            let mut old_layers: Vec<Option<Box<dyn RenderLayer>>> = self.layers.drain(..).map(Some).collect();
            let old_style_to_render = std::mem::take(&mut self.style_to_render);
            self.render_to_style.clear();

            let old_indices = layer_changes.old_indices();
            debug_assert_eq!(old_indices.len(), new_layers.len());

            // Extract retained layers first, then drop removed/replaced render
            // layers before constructing replacements with the same layer id.
            let mut retained: Vec<Option<Box<dyn RenderLayer>>> = old_indices
                .iter()
                .map(|old_style_idx| {
                    let old_style_idx = (*old_style_idx)?;
                    let idx = if old_style_to_render.is_empty() {
                        old_style_idx
                    } else {
                        old_style_to_render.get(old_style_idx).copied().flatten()?
                    };
                    old_layers.get_mut(idx).and_then(Option::take)
                })
                .collect();
            drop(old_layers);

            let mut next_layers = Vec::with_capacity(new_layers.len());
            let mut render_to_style = Vec::new();
            let mut style_to_render = Vec::new();

            for (new_idx, layer) in new_layers.iter().enumerate() {
                let render_layer = match retained.get_mut(new_idx).and_then(Option::take) {
                    Some(render_layer) => Some(render_layer),
                    None if old_indices.get(new_idx).copied().flatten().is_none() => {
                        create_render_layer(&self.registry, layer.style()).map(|mut render_layer| {
                            render_layer.transition(&clock.added_layer_transition);
                            render_layer
                        })
                    }
                    // Retained style layer whose type had no render layer.
                    None => None,
                };
                if let Some(render_layer) = render_layer {
                    let render_idx = next_layers.len();
                    next_layers.push(render_layer);
                    if !style_to_render.is_empty() {
                        render_to_style.push(new_idx);
                        style_to_render.push(Some(render_idx));
                    }
                } else {
                    // A layer type without a render layer is skipped.
                    if style_to_render.is_empty() {
                        render_to_style = (0..next_layers.len()).collect();
                        style_to_render = Vec::with_capacity(new_layers.len());
                        style_to_render.extend((0..next_layers.len()).map(Some));
                    }
                    style_to_render.push(None);
                }
            }

            self.layers = next_layers;
            self.render_to_style = render_to_style;
            self.style_to_render = style_to_render;
        }

        // Update render layers for changed layers.
        for &(new_idx, change) in layer_changes.changed() {
            if !change.restyles() {
                continue;
            }
            if let (Some(render_idx), Some(layer)) = (self.render_index_of(new_idx), new_layers.get(new_idx)) {
                self.layers[render_idx].restyle(&clock.transition, layer.style());
            }
        }

        if layer_changes.order_changed || !layer_changes.is_empty() {
            let mut stacks = layer::font_stacks(layers.iter().map(Layer::style));
            stacks.extend(self.tile_store.images().sprite_fonts().map(|font| vec![font.clone()]));
            self.tile_store.glyphs().evict(&stacks);
        }
    }

    /// Rebuilds the cached layer-to-source, source-to-layers, no-source-layer,
    /// and layer-to-placement-participant lookup tables.
    pub(super) fn rebuild_layer_maps(&mut self) {
        let source_count = self.sources_by_id.len();
        self.layers_by_source.resize_with(source_count, Vec::new);
        for indexes in &mut self.layers_by_source {
            indexes.clear();
        }
        self.filtered_layers_by_source.resize_with(source_count, Vec::new);
        self.source_filtered_dirty.clear();
        self.source_filtered_dirty.resize(source_count, true);

        self.no_source_layers.clear();
        self.layer_source_index.clear();
        self.layer_source_index.reserve(self.layers.len());
        self.layer_placement.clear();
        self.layer_placement.reserve(self.layers.len());

        for (index, layer) in self.layers.iter().enumerate() {
            let style = &layer.base().style;
            let source_idx = if style.info().source == SourceKind::None {
                self.no_source_layers.push(index);
                None
            } else {
                let source = style.base().source.as_str();
                self.sources_by_id.binary_search_by(|style_source| style_source.id().cmp(source)).ok()
            };
            if let Some(at) = source_idx {
                self.layers_by_source[at].push(index);
            }
            self.layer_source_index.push(source_idx);
            self.layer_placement.push(self.placements.participant_of(style.type_name()));
        }
        self.layer_maps_dirty = false;
    }

    /// Transitions and evaluates the layers whose values may have changed:
    /// the added and changed ones, the ones whose values depend on a zoom or
    /// global state that changed, the ones still transitioning or crossfading,
    /// and the visible ones that asked for another frame or reached their
    /// scheduled repaint time. Returns a per-layer mask (empty when none
    /// changed) of the layers whose evaluated constants changed, which lays
    /// their sources out again.
    pub(super) fn evaluate_layers(&mut self, layer_changes: &LayerChanges, clock: &mut FrameClock) -> Vec<bool> {
        let zoom = self.zoom_history.last_zoom;
        let layer_count = self.layers.len();
        let has_style_map = !self.style_to_render.is_empty();
        let render_to_style = &self.render_to_style;
        let layer_source_index = &self.layer_source_index;
        let source_filtered_dirty = &mut self.source_filtered_dirty;
        let mut constants_mask_changed: Vec<bool> = Vec::new();
        for (render_idx, layer) in self.layers.iter_mut().enumerate() {
            let style_idx = if has_style_map { render_to_style[render_idx] } else { render_idx };
            let layer_added_or_changed = layer_changes.change_at(style_idx).is_some();
            clock.evaluation.layer_changed = layer_added_or_changed;
            clock.evaluation.has_crossfade = layer.has_crossfade();

            // Only re-evaluate on change of zoom, camera, host, or global state
            // if the layer actually references it.
            let style_deps = layer.style_dependencies();
            let zoom_changed_and_matters =
                clock.zoom_changed && !layer_added_or_changed && style_deps.intersects(Dependency::ZOOM);
            let camera_changed_and_matters =
                clock.camera_changed && !layer_added_or_changed && style_deps.intersects(Dependency::CAMERA);
            let host_changed_and_matters =
                clock.host_changed && !layer_added_or_changed && style_deps.intersects(Dependency::HOST);
            let global_state_changed_and_matters = clock.global_state_changed
                && !layer_added_or_changed
                && style_deps.intersects(Dependency::GLOBAL_STATE);

            // A running transition may read the changed state too, from a
            // value the layer no longer has.
            if let Some(parameters) = &clock.global_state_transition
                && !layer_added_or_changed
                && (global_state_changed_and_matters || layer.has_transition())
            {
                layer.transition(parameters);
            }

            let repaint_due = is_visible_at(layer.as_ref(), zoom)
                && match layer.repaint() {
                    Repaint::Now => true,
                    Repaint::At(at) => clock.evaluation.now.is_none_or(|now| now >= at),
                    Repaint::Idle => false,
                };

            if layer_added_or_changed
                || zoom_changed_and_matters
                || (clock.zoom_changed && layer.uses_crossfade())
                || camera_changed_and_matters
                || host_changed_and_matters
                || global_state_changed_and_matters
                || clock.evaluation.has_crossfade
                || layer.has_transition()
                || repaint_due
            {
                let previous_evaluated = Arc::clone(&layer.base().evaluated_properties);
                layer.evaluate(&clock.evaluation);
                if layer_added_or_changed || !Arc::ptr_eq(&previous_evaluated, &layer.base().evaluated_properties) {
                    if let Some(source_idx) = layer_source_index.get(render_idx).copied().flatten() {
                        source_filtered_dirty[source_idx] = true;
                    }
                    if !previous_evaluated.style().repaints_rows()
                        && !previous_evaluated.has_same_constants(layer.base().evaluated_properties.as_ref())
                    {
                        if constants_mask_changed.is_empty() {
                            constants_mask_changed.resize(layer_count, false);
                        }
                        constants_mask_changed[render_idx] = true;
                    }
                }
            }
        }
        constants_mask_changed
    }

    /// Makes and removes the render sources for the sources that changed,
    /// keeping `self.render_sources` aligned 1-to-1 with `self.sources_by_id`,
    /// and gives every source the update's feature state.
    pub(super) fn apply_source_diff(
        &mut self,
        previous_sources_by_id: Option<Vec<Source>>,
        source_diff: &ItemChanges<Source>,
        update_parameters: &UpdateParameters,
    ) {
        if let Some(previous_sources_by_id) = previous_sources_by_id {
            let mut old = previous_sources_by_id.into_iter().zip(std::mem::take(&mut self.render_sources)).peekable();
            let mut next = Vec::with_capacity(self.sources_by_id.len());
            for style_source in &self.sources_by_id {
                let id = style_source.id();
                while let Some((_, render_source)) = old.next_if(|(old_source, _)| old_source.id() < id) {
                    if let Some(key) = render_source.and_then(|source| source.tiles()) {
                        self.tile_store.remove_source(key);
                    }
                }
                let existing = if let Some((_, render_source)) = old.next_if(|(old_source, _)| old_source.id() == id) {
                    if source_diff.removed.contains_key(id) {
                        if let Some(key) = render_source.and_then(|source| source.tiles()) {
                            self.tile_store.remove_source(key);
                        }
                        None
                    } else {
                        render_source
                    }
                } else {
                    None
                };
                let slot = match existing {
                    Some(render_source) => Some(render_source),
                    None if source_diff.added.contains_key(id) => {
                        render_source::create(&self.registry, style_source, &mut self.tile_store)
                    }
                    None => None,
                };
                next.push(slot);
            }
            for (_, render_source) in old {
                if let Some(key) = render_source.and_then(|source| source.tiles()) {
                    self.tile_store.remove_source(key);
                }
            }
            self.render_sources = next;
        }

        // The update carries the map's whole feature state, so a render
        // source, whether new, kept or rebuilt after `clear_data`, shows the
        // state of the update it renders. A source whose state the update
        // didn't change does nothing.
        for (style_source, render_source) in self.sources_by_id.iter().zip(&self.render_sources) {
            if let Some(render_source) = render_source
                && let Some((source, _)) = render_source.tiles().and_then(|key| self.tile_store.source_mut(key))
            {
                source.info.feature_state.set_states(update_parameters.feature_states.get(style_source.id()));
            }
        }
    }

    /// Chooses the layers the frame draws, into `frame`, and updates each
    /// source's tiles for the layers it has: whether it needs tiles at all,
    /// and whether they lay out again. Returns whether each layer draws.
    pub(super) fn update_sources(
        &mut self,
        update_parameters: &UpdateParameters,
        layers: &LayerList,
        layer_changes: &LayerChanges,
        constants_mask_changed: &[bool],
        clock: &FrameClock,
        frame: &mut Frame,
    ) -> Vec<bool> {
        let mut will_render: Vec<bool> = vec![false; self.layers.len()];

        for &index in &self.no_source_layers {
            let layer = &self.layers[index];
            let style = &layer.base().style;
            if style.base().visibility != mln_style::types::VisibilityType::None
                && layer.supports_zoom(self.zoom_history.last_zoom)
            {
                // On the globe the background is a sphere mesh, not the
                // backdrop, over terrain it drapes, and routed it draws
                // into a shared target, so it stays a layer. Past the
                // horizon the frame stays clear, so it covers only the
                // ground there. A translucent background over a non-transparent
                // clear color also stays a layer so it blends over the clear.
                if self.background_layer_as_color
                    && !self.routing.routes(index)
                    && frame.sky.is_none()
                    && !update_parameters.view.is_globe()
                    && !update_parameters.view.shows_horizon()
                    && !frame.terrain
                    && layers.first().is_some_and(|first| Arc::ptr_eq(style, first.style()))
                    && let Some(solid_background) = layer.base().evaluation.solid
                    && (frame.background_color.alpha() == 0.0 || solid_background.alpha() >= 1.0)
                {
                    let light = self.render_light.evaluated();
                    let mix = light.resolved_ground_lighting_mix(
                        layer.lighting_mix().unwrap_or(mln_style::interpolate::NO_NUMBER),
                    );
                    frame.background_lighting_mix = Some(mix);
                    frame.background_color = if mix > 0.0 {
                        let f = crate::render::light::GroundLight::of(light, &update_parameters.view).flat_factor(mix);
                        let [r, g, b, a] = solid_background.to_srgb();
                        mln_style::color::Color::rgba(r * f[0], g * f[1], b * f[2], a)
                    } else {
                        solid_background
                    };
                    continue; // This layer is shown with background color,
                    // and it shall not be added to render items.
                }
                will_render[index] = true;
            }
        }

        let has_transforms = !self.transform_plan.is_empty();

        // Prepare auxiliary sources and target sources that read external
        // auxiliary sources before Pass 1 so their zoom ranges are current for
        // compatibility checks and auxiliary tile reads.
        if has_transforms {
            for (style_source, source) in self.sources_by_id.iter().zip(&mut self.render_sources) {
                let id = style_source.id();
                if (self.transform_plan.is_aux_source(id) || !self.transform_plan.aux_sources_for(id).is_empty())
                    && let Some(source) = source
                {
                    source.update_origin(&mut self.tile_store, style_source, update_parameters);
                }
            }
        }

        let layers_by_source = std::mem::take(&mut self.layers_by_source);

        // Pass 1: update all sources that are not external auxiliary sources.
        for (source_idx, source_layers) in layers_by_source.iter().enumerate() {
            if has_transforms && self.transform_plan.is_aux_source(self.sources_by_id[source_idx].id()) {
                continue;
            }
            self.update_one_source(
                source_idx,
                source_layers,
                &[],
                update_parameters,
                layer_changes,
                constants_mask_changed,
                clock,
                &mut will_render,
            );
        }

        // Pass 2: collect auxiliary tile reads from the updated target covers
        // for the external auxiliary sources that remain active at this zoom,
        // and update each auxiliary source.
        if has_transforms {
            let mut aux_reads_by_key: HashMap<SourceKey, Vec<DataTileID>> = HashMap::default();
            for (style_source, render_source) in self.sources_by_id.iter().zip(&self.render_sources) {
                if self.transform_plan.aux_sources_for(style_source.id()).is_empty() {
                    continue;
                }
                let Some(target_tiles) =
                    render_source.as_ref().and_then(RenderSource::tiles).and_then(|key| self.tile_store.source(key))
                else {
                    continue;
                };
                let Some(target_style) = target_tiles.source_style_ref() else {
                    continue;
                };
                for &aux_key in &target_style.transforms.external_aux {
                    let Some(aux_cover) = self.tile_store.source(aux_key).and_then(|tiles| tiles.info.cover) else {
                        continue;
                    };
                    let zoom_range = aux_cover.zoom_range;
                    let reads = aux_reads_by_key.entry(aux_key).or_default();
                    for tile in target_tiles.cover() {
                        if tile.id.canonical.z < zoom_range.min {
                            continue;
                        }
                        let aux_z = tile.id.canonical.z.min(zoom_range.max);
                        let canonical = if aux_z == tile.id.canonical.z {
                            tile.id.canonical
                        } else {
                            tile.id.canonical.scaled_to(aux_z)
                        };
                        reads.push(DataTileID::new(canonical.z, canonical));
                    }
                }
            }

            for (source_idx, source_layers) in layers_by_source.iter().enumerate() {
                let source_id = self.sources_by_id[source_idx].id();
                if !self.transform_plan.is_aux_source(source_id) {
                    continue;
                }
                let mut reads = self
                    .render_sources
                    .get(source_idx)
                    .and_then(Option::as_ref)
                    .and_then(RenderSource::tiles)
                    .and_then(|key| aux_reads_by_key.remove(&key))
                    .unwrap_or_default();
                reads.sort_unstable();
                reads.dedup();
                self.update_one_source(
                    source_idx,
                    source_layers,
                    &reads,
                    update_parameters,
                    layer_changes,
                    constants_mask_changed,
                    clock,
                    &mut will_render,
                );
            }
        }

        self.layers_by_source = layers_by_source;
        frame.layers = (0..).zip(&will_render).filter_map(|(index, &draws)| draws.then_some(index)).collect();
        will_render
    }

    #[expect(clippy::too_many_arguments, reason = "per-source update helper")]
    fn update_one_source(
        &mut self,
        source_idx: usize,
        indexes: &[usize],
        aux_reads: &[DataTileID],
        update_parameters: &UpdateParameters,
        layer_changes: &LayerChanges,
        constants_mask_changed: &[bool],
        clock: &FrameClock,
        will_render: &mut [bool],
    ) {
        let Some(source_key) = self.render_sources.get(source_idx).and_then(Option::as_ref).map(RenderSource::tiles)
        else {
            return;
        };
        let mut tile_parameters = TileParameters {
            shadow_displacement: glam::DVec2::ZERO,
            pixel_ratio: update_parameters.pixel_ratio,
            view: &update_parameters.view,
            min_zoom: update_parameters.min_zoom,
            max_zoom: update_parameters.max_zoom,
            file_source: update_parameters.file_source.clone(),
            mode: update_parameters.mode,
            time: update_parameters.time_point,
            prefetch_zoom_delta: update_parameters.prefetch_zoom_delta,
            tile_lod_zoom_tolerance: update_parameters.tile_lod_zoom_tolerance,
            tile_lod_zoom_shift: update_parameters.tile_lod_zoom_shift,
            subdivision_granularity: update_parameters.subdivision_granularity,
            global_state: self.global_state.clone(),
            font_faces: update_parameters.font_faces.clone(),
            glyph_url: update_parameters.style.glyph_url(),
            placement_commits: self.placements.commits(),
            terrain: self.terrain.cover(),
        };
        let style_source = self.sources_by_id[source_idx].clone();
        let rebuild_filtered = self.source_filtered_dirty[source_idx];
        let mut filtered_layers = std::mem::take(&mut self.filtered_layers_by_source[source_idx]);
        if rebuild_filtered {
            filtered_layers.clear();
            filtered_layers.reserve(indexes.len());
        }
        let mut source_needs_rendering = false;
        let mut source_needs_relayout = false;
        let mut source_min_elevation = 0.0_f32;
        let mut height_shadow_layers: SmallVec<[usize; 2]> = SmallVec::new();
        let source_tiles = source_key.and_then(|key| self.tile_store.source(key));
        for &index in indexes {
            let layer = &self.layers[index];
            if !layer.renders_source() {
                continue;
            }
            let style = &layer.base().style;
            let layer_is_visible = style.base().visibility != mln_style::types::VisibilityType::None;
            let zoom_fits_layer = layer.supports_zoom(self.zoom_history.last_zoom);
            // A global state change requires a relayout of this layer's
            // source if one of the changed state properties is
            // referenced by anything that is baked into the tile's
            // buckets.
            let global_state_requires_relayout = {
                if !clock.global_state_changed
                    || !(style.layout_dependencies() | layer.base().evaluated_properties.evaluated_dependencies())
                        .intersects(Dependency::GLOBAL_STATE)
                {
                    false
                } else if clock.changed_global_state_keys.is_none() {
                    true
                } else {
                    let mut refs = VecSet::new();
                    style.collect_layout_global_state_refs(&mut refs);
                    layer.base().evaluated_properties.collect_evaluated_global_state_refs(&mut refs);
                    mln_style::expression::global_state_refs_intersect(
                        Some(&refs),
                        clock.changed_global_state_keys.as_deref(),
                    )
                }
            };
            let host_requires_relayout = {
                if !clock.host_changed
                    || !(style.layout_dependencies() | layer.base().evaluated_properties.evaluated_dependencies())
                        .intersects(Dependency::HOST)
                {
                    false
                } else if clock.invalidated_host_functions.is_none() {
                    true
                } else {
                    let mut refs = VecSet::new();
                    style.collect_layout_host_function_refs(&mut refs);
                    layer.base().evaluated_properties.collect_evaluated_host_function_refs(&mut refs);
                    host_function_refs_intersect(Some(&refs), clock.invalidated_host_functions.as_deref())
                }
            };
            let style_idx = self.style_index_of(index);
            source_needs_relayout = source_needs_relayout
                || constants_mask_changed.get(index).copied().unwrap_or(false)
                || layer_changes.change_at(style_idx).is_some_and(LayerChange::relayouts)
                || global_state_requires_relayout
                || host_requires_relayout;
            if layer_is_visible {
                if rebuild_filtered {
                    filtered_layers.push(Arc::clone(&layer.base().evaluated_properties));
                }
                if zoom_fits_layer {
                    source_needs_rendering = true;
                    if update_parameters.mode != MapMode::Tile && layer.tile_order() == TileOrder::ById {
                        if layer.casts_shadow() {
                            tile_parameters.shadow_displacement = crate::render::shadow::fit::shadow_displacement(
                                self.render_light.evaluated(),
                                &update_parameters.view,
                            );
                        } else if layer.base().evaluation.casts_shadow
                            && layer.base().evaluated_properties.entry().draws_heights()
                        {
                            height_shadow_layers.push(index);
                        }
                    }
                    will_render[index] = true;
                    let evaluation = layer.base().evaluation;
                    if evaluation.min_elevation < source_min_elevation {
                        source_min_elevation = evaluation.min_elevation;
                    }
                    if evaluation.min_elevation_from_buckets
                        && let Some(tiles) = source_tiles
                    {
                        let layer_id = style.base().id.as_str();
                        for contents in tiles.cover().filter_map(|tile| tile.contents()) {
                            if let Some(bucket) = contents.bucket(&**style) {
                                let elevation = bucket.min_elevation(layer_id);
                                if elevation < source_min_elevation {
                                    source_min_elevation = elevation;
                                }
                            }
                        }
                    }
                }
            }
        }
        self.source_filtered_dirty[source_idx] = false;
        if !self.transform_plan.is_empty()
            && self.transform_plan.aux_filter_needs_relayout(
                &filtered_layers,
                clock.global_state_changed,
                clock.changed_global_state_keys.as_deref(),
                clock.host_changed,
                clock.invalidated_host_functions.as_deref(),
            )
        {
            source_needs_relayout = true;
        }
        let source_transforms = if self.transform_plan.is_empty() {
            SourceTransforms::default()
        } else {
            let target_max_zoom = self.render_sources[source_idx]
                .as_ref()
                .and_then(|src| src.cover(&self.tile_store))
                .map(|cover| cover.zoom_range.max);
            let sources_by_id = &self.sources_by_id;
            let render_sources = &self.render_sources;
            let tile_store = &self.tile_store;
            let zoom = self.zoom_history.last_zoom;
            source_key.map_or_else(SourceTransforms::default, |key| {
                self.transform_plan.for_source(style_source.id(), key, target_max_zoom, zoom, &filtered_layers, |id| {
                    let src = render_source_in(sources_by_id, render_sources, id)?;
                    Some((src.tiles()?, src.cover(tile_store).map(|cover| cover.zoom_range.min)))
                })
            })
        };
        if let Some(source) = self.render_sources[source_idx].as_mut() {
            if tile_parameters.shadow_displacement == glam::DVec2::ZERO && !height_shadow_layers.is_empty() {
                let displacement = crate::render::shadow::fit::shadow_displacement(
                    self.render_light.evaluated(),
                    &update_parameters.view,
                );
                if displacement != glam::DVec2::ZERO {
                    source.update_origin(&mut self.tile_store, &style_source, update_parameters);
                    if let Some(tiles) = source_key.and_then(|key| self.tile_store.source(key))
                        && height_shadow_layers
                            .iter()
                            .any(|&idx| tiles.height_range(&*self.layers[idx].base().evaluated_properties).is_some())
                    {
                        tile_parameters.shadow_displacement = displacement;
                    }
                }
            }
            if source_min_elevation < 0.0 {
                let extended = update_parameters.view.with_min_content_elevation(f64::from(source_min_elevation));
                let params = tile_parameters.with_view(&extended);
                source.update_with_transforms(
                    &mut self.tile_store,
                    style_source,
                    &filtered_layers,
                    &source_transforms,
                    aux_reads,
                    source_needs_rendering,
                    source_needs_relayout,
                    &params,
                );
            } else {
                source.update_with_transforms(
                    &mut self.tile_store,
                    style_source,
                    &filtered_layers,
                    &source_transforms,
                    aux_reads,
                    source_needs_rendering,
                    source_needs_relayout,
                    &tile_parameters,
                );
            }
        }
        self.filtered_layers_by_source[source_idx] = filtered_layers;
    }

    /// The frame's placement step: places across tiles for a continuous
    /// map, when the last placement isn't recent, or all at once for a still
    /// image. Sets the frame's fade and repaint parameters, and returns
    /// whether the frame placed, or dropped the placement.
    pub(super) fn place(&mut self, update_parameters: &Arc<UpdateParameters>, frame: &mut Frame) -> bool {
        let fading_tiles = self.tile_store.has_fading_tiles();
        let reads_collision_shapes = frame.layers.iter().any(|&index| {
            self.layers.get(index as usize).is_some_and(|layer| layer.base().evaluation.reads_collision_shapes)
        });
        self.placements.record_tested(reads_collision_shapes);
        let placed = self.placements.place(update_parameters, self.terrain.ground(), &self.tile_store, fading_tiles);
        frame.collision_shapes = self.placements.tested();
        frame.placement_changed = placed.changed;
        frame.symbol_fade_change = placed.fade;
        if update_parameters.mode == MapMode::Continuous {
            frame.repaint =
                if self.has_transitions(update_parameters.time_point) || self.tile_store.has_pending_replies() {
                    Repaint::Now
                } else {
                    placed.repaint_at.map_or(Repaint::Idle, Repaint::At).merge(self.layer_repaint())
                };
        }
        placed.changed
    }

    /// The earliest scheduled repaint requested by a visible layer at the
    /// current zoom whose last evaluation didn't already ask for an immediate
    /// repaint.
    fn layer_repaint(&self) -> Repaint {
        let zoom = self.zoom_history.last_zoom;
        self.layers
            .iter()
            .filter(|layer| is_visible_at(layer.as_ref(), zoom))
            .map(|layer| layer.repaint())
            .filter(|repaint| matches!(repaint, Repaint::At(_)))
            .fold(Repaint::Idle, Repaint::merge)
    }

    pub(crate) fn has_transitions(&self, time_point: Option<Instant>) -> bool {
        if self.render_light.has_transition() {
            return true;
        }

        if self.render_sky.as_ref().is_some_and(crate::render::sky::RenderSky::has_transition) {
            return true;
        }

        let zoom = self.zoom_history.last_zoom;
        if self.layers.iter().any(|layer| {
            layer.has_transition() || (is_visible_at(layer.as_ref(), zoom) && layer.repaint() == Repaint::Now)
        }) {
            return true;
        }

        // What cross-fades follows the zoom history rather than a property's
        // transition: the map draws until the fade ends, only when a visible
        // layer actually uses cross-faded properties.
        if self.zoom_history.cross_fading(time_point, self.cross_fade_duration)
            && self.layers.iter().any(|layer| is_visible_at(layer.as_ref(), zoom) && layer.uses_crossfade())
        {
            return true;
        }

        if self.placements.has_transitions(time_point) {
            return true;
        }

        self.tile_store.has_fading_tiles() || self.tile_store.has_tile_fades()
    }

    pub(crate) fn is_loaded(&self) -> bool {
        // do the simple boolean check before iterating over all the tiles in
        // all the sources
        if !self.tile_store.images().is_loaded() {
            return false;
        }

        for source in self.render_sources.iter().flatten() {
            if !source.is_loaded(&self.tile_store) {
                return false;
            }
        }

        true
    }
}
