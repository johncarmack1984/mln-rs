//! A renderer's placements: its participants, the frame's placing layers,
//! and the frame's steps, which `placement`'s comment lists.

use std::any::Any;
use std::borrow::Cow;
use std::sync::Arc;

use mln_style::expression::EvaluationContext;
use mln_style::layer::{ErasedLayerStyle, layer_type_name};
use mln_style::property::value::PropertyValue;
use mln_style::time::Instant;

use super::index::{CollisionGroups, Collisions};
use super::schedule::{PlacementState, Placing};
use super::{
    CollectCx, CollisionGroup, CommitCx, LaidBuckets, PlaceCx, Placed, PlacedSymbolData, Placement,
    PlacementController, PlacementInputs, PlacingLayer, PrepareCx, Prepared, TestedShape, UpdateCx,
};
use crate::Registry;
use crate::camera::View;
use crate::layer::layer_drawing::ChangedBuckets;
use crate::layer::layer_type::EvaluatedLayer;
use crate::layer::render_layer::{FrameSourceTiles, Layer, RenderLayer, recycle_empty};
use crate::map::MapMode;
use crate::placement::CollisionIndex;
use crate::render::terrain::TerrainElevation;
use crate::render::tile::FrameTile;
use crate::render::update_parameters::UpdateParameters;
use crate::worker::job::SourceKey;

/// A [`Placement`] of any layer type, as the engine calls it.
pub(crate) trait ErasedPlacement {
    /// The name of the participant's layer type.
    fn layer_type(&self) -> &str;
    /// [`Placement::begin_frame`].
    fn begin_frame(&mut self);
    /// [`Placement::collect`] of `layer`, a layer of the participant's
    /// type, from the tiles its update found in `tiles`, those of its
    /// source `source`. Returns whether the layer places.
    fn collect(
        &mut self,
        key: usize,
        layer: &dyn RenderLayer,
        tiles: Option<FrameSourceTiles<'_>>,
        source: Option<SourceKey>,
    ) -> bool;
    fn prepare(&mut self, layers: &[PlacingLayer], cx: &mut PrepareCx<'_>) -> Prepared;
    fn begin(&mut self, cx: &mut PlaceCx<'_>);
    fn place_crossing(&mut self, layers: &[PlacingLayer], cx: &mut PlaceCx<'_>);
    fn place(&mut self, layer: &PlacingLayer, cx: &mut PlaceCx<'_>);
    fn commit(&mut self, cx: &mut CommitCx<'_>) -> Placed;
    fn update(&mut self, cx: &mut UpdateCx<'_>);
    fn forget_buckets(&mut self);
    fn forget_placement(&mut self);
    fn clear_offscreen(&mut self) {}
    fn handle_wrap_jump(&mut self, wrap_delta: i16);
    fn as_any(&self) -> &dyn Any;
}

struct HostedPlacement<P: Placement> {
    participant: P,
    /// Reusable scratch buffer for per-frame `FrameTile` slices passed to
    /// [`Placement::collect`].
    frame_tiles: Vec<FrameTile<'static, P::Layer>>,
}

/// A new participant of `P`'s type, as the engine calls it.
pub(crate) fn participant<P: Placement>() -> Box<dyn ErasedPlacement> {
    Box::new(HostedPlacement { participant: P::default(), frame_tiles: Vec::new() })
}

impl<P: Placement> ErasedPlacement for HostedPlacement<P> {
    fn layer_type(&self) -> &str {
        layer_type_name::<<P::Layer as Layer>::Style>()
    }

    fn begin_frame(&mut self) {
        Placement::begin_frame(&mut self.participant);
    }

    fn collect(
        &mut self,
        key: usize,
        layer: &dyn RenderLayer,
        tiles: Option<FrameSourceTiles<'_>>,
        source: Option<SourceKey>,
    ) -> bool {
        let base = layer.base();
        let any: &dyn Any = &*base.evaluated_properties;
        let Some(values) = any.downcast_ref::<EvaluatedLayer<<P::Layer as Layer>::Style>>() else {
            debug_assert!(false, "a layer of another type than its participant's");
            return false;
        };
        let mut frame_tiles: Vec<FrameTile<'_, P::Layer>> = recycle_empty(std::mem::take(&mut self.frame_tiles));
        if let Some(tiles) = tiles {
            tiles.at_into::<P::Layer>(tiles.found(base.found()), &base.style.base().id, &mut frame_tiles);
        }
        let placed = Placement::collect(&mut self.participant, &CollectCx { key, values, source }, &frame_tiles);
        self.frame_tiles = recycle_empty(frame_tiles);
        placed
    }

    fn prepare(&mut self, layers: &[PlacingLayer], cx: &mut PrepareCx<'_>) -> Prepared {
        Placement::prepare(&mut self.participant, layers, cx)
    }

    fn begin(&mut self, cx: &mut PlaceCx<'_>) {
        Placement::begin(&mut self.participant, cx);
    }

    fn place_crossing(&mut self, layers: &[PlacingLayer], cx: &mut PlaceCx<'_>) {
        Placement::place_crossing(&mut self.participant, layers, cx);
    }

    fn place(&mut self, layer: &PlacingLayer, cx: &mut PlaceCx<'_>) {
        Placement::place(&mut self.participant, layer, cx);
    }

    fn commit(&mut self, cx: &mut CommitCx<'_>) -> Placed {
        Placement::commit(&mut self.participant, cx)
    }

    fn update(&mut self, cx: &mut UpdateCx<'_>) {
        Placement::update(&mut self.participant, cx);
    }

    fn forget_buckets(&mut self) {
        Placement::forget_buckets(&mut self.participant);
    }

    fn forget_placement(&mut self) {
        Placement::forget_placement(&mut self.participant);
    }

    fn clear_offscreen(&mut self) {
        Placement::clear_offscreen(&mut self.participant);
    }

    fn handle_wrap_jump(&mut self, wrap_delta: i16) {
        Placement::handle_wrap_jump(&mut self.participant, wrap_delta);
    }

    fn as_any(&self) -> &dyn Any {
        &self.participant
    }
}

/// A layer that places in the frame.
struct FrameLayer {
    /// The layer's participant, by its index.
    participant: usize,
    /// What the participant collected the layer by.
    key: usize,
    /// The layer's style, which says what collision groups it is in.
    style: Arc<dyn ErasedLayerStyle>,
}

/// What a frame's placement step did.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PlacedFrame {
    /// Whether the frame placed, or dropped the placement.
    pub(crate) changed: bool,
    /// How far what shows has faded, which the frame's shaders fade on by.
    pub(crate) fade: f32,
    /// When the frame should draw again for a placement the schedule held
    /// back.
    pub(crate) repaint_at: Option<Instant>,
}

/// A renderer's placements: one participant of each placing layer type in
/// its registry, the schedule, and the frame's placing layers.
pub(crate) struct Placements {
    controller: PlacementController,
    participants: Vec<Box<dyn ErasedPlacement>>,
    /// The frame's placing layers, bottom to top.
    layers: Vec<FrameLayer>,
    /// The frame's placing layers in the order they place, topmost first,
    /// each with its participant.
    order: Vec<(usize, PlacingLayer)>,
    /// The frame's placing layers as each participant gets them, by
    /// participant, bottom to top.
    placing: Vec<Vec<PlacingLayer>>,
    /// Which of the collision groups of the frame's placing layers collide.
    collisions: Collisions,
    /// The collision groups of the layers the current placement placed, in
    /// the order they placed.
    placed_groups: Vec<CollisionGroup>,
    /// Whether tile-mode placements record what they place.
    collect_records: bool,
    /// Whether placements record the shapes they test.
    record_tested: bool,
}

impl Placements {
    /// The placements of a renderer of `registry`.
    pub(crate) fn new(registry: &Registry) -> Self {
        Placements::with_participants(
            registry.placing_types().map(super::super::registry::PlacementFactory::make).collect(),
        )
    }

    fn with_participants(participants: Vec<Box<dyn ErasedPlacement>>) -> Self {
        Placements {
            controller: PlacementController::new(),
            placing: participants.iter().map(|_| Vec::new()).collect(),
            participants,
            layers: Vec::new(),
            order: Vec::new(),
            collisions: Collisions::default(),
            placed_groups: Vec::new(),
            collect_records: false,
            record_tested: false,
        }
    }

    /// Begins a frame: no layer places yet.
    pub(crate) fn begin_frame(&mut self) {
        self.layers.clear();
        for participant in &mut self.participants {
            participant.begin_frame();
        }
    }

    /// Returns the index of the participant registered for `layer_type`, if any.
    #[must_use]
    pub(crate) fn participant_of(&self, layer_type: &str) -> Option<usize> {
        self.participants.iter().position(|participant| participant.layer_type() == layer_type)
    }

    /// Collects `layer`, the frame's layer at `key`, into the participant at
    /// `participant`, once its update found its tiles in `tiles`, those of its
    /// source `source`.
    pub(crate) fn collect_for(
        &mut self,
        participant: usize,
        key: usize,
        layer: &dyn RenderLayer,
        tiles: Option<FrameSourceTiles<'_>>,
        source: Option<SourceKey>,
    ) {
        if self.participants[participant].collect(key, layer, tiles, source) {
            self.layers.push(FrameLayer { participant, key, style: Arc::clone(&layer.base().style) });
        }
    }

    /// The frame's placement step, at `update_parameters`, on `ground`
    /// where terrain draws: places when the schedule says so, of the
    /// buckets of `buckets`, whose sources hold tiles that wait for
    /// placement to fade them out where `fading_tiles`.
    pub(crate) fn place(
        &mut self,
        update_parameters: &UpdateParameters,
        ground: Option<&Arc<TerrainElevation>>,
        buckets: &dyn LaidBuckets,
        fading_tiles: bool,
    ) -> PlacedFrame {
        self.order_layers(update_parameters);
        let view = &update_parameters.view;
        let mut prepared = Prepared::default();
        for (participant, layers) in self.participants.iter_mut().zip(&self.placing) {
            let mut cx =
                PrepareCx { view, mode: update_parameters.mode, ground: ground.map(|ground| &**ground), buckets };
            let participant = participant.prepare(layers, &mut cx);
            prepared.added |= participant.added;
            prepared.changed |= participant.changed;
        }

        let time = update_parameters.time_point;
        let inputs = PlacementInputs::new(update_parameters, ground);
        let mut placed = PlacedFrame { changed: false, fade: 1.0, repaint_at: None };
        if update_parameters.mode == MapMode::Continuous {
            for (participant, layers) in self.participants.iter_mut().zip(&self.placing) {
                if layers.is_empty() {
                    participant.forget_buckets();
                    participant.forget_placement();
                }
            }
            if self.layers.is_empty() {
                // Nothing places: drop the placement and its query data.
                placed.changed = self.controller.reset();
                return placed;
            }
            // Placement runs again, at most once per update period, when it
            // would place differently, and while the sources hold tiles that
            // wait for placements to fade them out. Until it may, the frame
            // says when, rather than asking for frames that would show the
            // same. In a flat view, new items show soon; a tilted view
            // places less often, for speed: its new items are mostly far
            // away.
            let period_override = (prepared.added && view.pitch() == 0.0).then_some(Prepared::SOON);
            // A placement that didn't record the shapes it tested places
            // again for a layer that reads them.
            let unrecorded = self.record_tested && self.controller.placement().tested().is_none();
            let stale =
                self.controller.is_stale(&inputs) || prepared.changed || fading_tiles || unrecorded || self.regrouped();
            let next_placement_at = self.controller.next_placement_at(&inputs, period_override);
            let due = match (next_placement_at, time) {
                (Some(at), Some(now)) => now >= at,
                _ => true,
            };
            placed.changed = stale && due;
            if placed.changed {
                let prev = self.controller.take_placement();
                let mut placement = PlacementState::create(inputs.clone(), time, Some(prev));
                placement.record_tested(self.record_tested);
                let placement = self.run(placement, buckets);
                self.controller.set_placement(placement);
                // A placement whose symbols haven't reached the end of their
                // fade places again once due, so the frame says when.
                if self.controller.is_stale(&inputs) {
                    placed.repaint_at = self.controller.next_placement_at(&inputs, None);
                }
            } else if stale {
                placed.repaint_at = next_placement_at;
            }
            placed.fade = self.controller.placement().fade(time);
        } else {
            if self.layers.is_empty() {
                // Nothing to place: drop the earlier image's placement, so
                // queries don't find what it placed.
                placed.changed = self.controller.reset();
                for participant in &mut self.participants {
                    participant.forget_placement();
                }
            } else {
                let mut placement = PlacementState::create(inputs, time, None);
                placement.collect_records(self.collect_records);
                placement.record_tested(self.record_tested);
                let placement = self.run(placement, buckets);
                self.controller.set_placement(placement);
                placed.changed = true;
            }
            for participant in &mut self.participants {
                participant.forget_buckets();
            }
        }
        placed
    }

    /// Orders the frame's placing layers: their positions, topmost first,
    /// and their collision groups.
    fn order_layers(&mut self, update_parameters: &UpdateParameters) {
        let layers = self.layers.iter().map(|layer| (layer.participant, layer.key, &*layer.style));
        order_layers(layers, update_parameters, &mut self.order, &mut self.collisions);
        for layers in &mut self.placing {
            layers.clear();
        }
        for &(participant, layer) in self.order.iter().rev() {
            self.placing[participant].push(layer);
        }
    }

    /// Whether the frame's placing layers are in other collision groups
    /// than the current placement placed them in, or the groups collide
    /// otherwise.
    fn regrouped(&self) -> bool {
        self.collisions != *self.controller.placement().collision_index().collisions()
            || !self.order.iter().map(|(_, layer)| layer.group).eq(self.placed_groups.iter().copied())
    }

    /// [`run`] of the renderer's participants.
    fn run(&mut self, placement: PlacementState, buckets: &dyn LaidBuckets) -> PlacementState {
        let mut participants: Vec<&mut dyn ErasedPlacement> = self
            .participants
            .iter_mut()
            .map(|participant| -> &mut dyn ErasedPlacement { &mut **participant })
            .collect();
        self.placed_groups.clear();
        self.placed_groups.extend(self.order.iter().map(|(_, layer)| layer.group));
        run(placement, &mut participants, &self.order, &self.placing, &self.collisions, buckets)
    }

    /// Brings the buckets of the frame's layers to the current placement:
    /// the frame `placed` or dropped it, if it did. The buckets whose
    /// vertices changed go in `changed`.
    pub(crate) fn update(
        &mut self,
        view: &View,
        mode: MapMode,
        placed: bool,
        buckets: &dyn LaidBuckets,
        changed: &mut ChangedBuckets,
        visible_images: &mut mln_style::hash::HashSet<String>,
    ) {
        let (index, ground) = self.controller.placement_mut().index_and_ground();
        for participant in &mut self.participants {
            let mut cx = UpdateCx {
                view,
                mode,
                placed,
                ground,
                index: &mut *index,
                buckets,
                changed: &mut *changed,
                visible_images,
            };
            participant.update(&mut cx);
        }
    }

    /// Shifts wrap-keyed placement state across all participants when the
    /// camera's longitude wraps across the antimeridian.
    pub(crate) fn handle_wrap_jump(&mut self, wrap_delta: i16) {
        for participant in &mut self.participants {
            participant.handle_wrap_jump(wrap_delta);
        }
    }

    /// Returns the participant of type `P`, if registered.
    pub(crate) fn get<P: Placement>(&self) -> Option<&P> {
        self.participants.iter().find_map(|p| p.as_any().downcast_ref::<P>())
    }

    /// Returns the participant registered for `layer_type`, if any.
    pub(crate) fn get_by_layer_type(&self, layer_type: &str) -> Option<&dyn Any> {
        self.participants.iter().find(|p| p.layer_type() == layer_type).map(|p| p.as_any())
    }

    /// Forgets what the participants keep of the renderer's buckets, which
    /// went.
    pub(crate) fn forget_buckets(&mut self) {
        for participant in &mut self.participants {
            participant.forget_buckets();
            participant.forget_placement();
        }
    }

    /// Drops offscreen cached placement state across all participants while
    /// preserving active tiles.
    pub(crate) fn clear_offscreen(&mut self) {
        for participant in &mut self.participants {
            participant.clear_offscreen();
        }
    }

    /// The current placement's index, which queries read.
    pub(crate) fn index(&self) -> &CollisionIndex {
        self.controller.placement().collision_index()
    }

    /// How many placements the renderer has committed, each reset to the
    /// empty placement included.
    pub(crate) fn commits(&self) -> u64 {
        self.controller.commits()
    }

    /// Whether what shows still fades at `now`.
    pub(crate) fn has_transitions(&self, now: Option<Instant>) -> bool {
        self.controller.has_transitions(now)
    }

    /// Has tile-mode placements record what they place, or stop.
    pub(crate) fn collect_placed_symbol_data(&mut self, enable: bool) {
        self.collect_records = enable;
    }

    /// What the current tile-mode placement placed, while placements
    /// record it.
    pub(crate) fn placed_symbols_data(&self) -> &[PlacedSymbolData] {
        self.controller.placement().records()
    }

    /// Has placements record the shapes they test, or stop.
    pub(crate) fn record_tested(&mut self, enable: bool) {
        self.record_tested = enable;
    }

    /// The shapes the current placement tested, while placements record
    /// them.
    pub(crate) fn tested(&self) -> Option<Arc<Vec<TestedShape>>> {
        self.controller.placement().tested().filter(|_| self.record_tested).cloned()
    }
}

/// Resolves a layer's `collision_groups` property at `context`, borrowing
/// constants without allocating and falling back to `None` (the default group)
/// when undefined or when expression evaluation fails.
fn resolve_collision_groups<'a>(
    value: Option<&'a PropertyValue<Vec<String>>>,
    context: &EvaluationContext<'_>,
) -> Option<Cow<'a, [String]>> {
    match value {
        None | Some(PropertyValue::Undefined) => None,
        Some(PropertyValue::Constant(groups)) => Some(Cow::Borrowed(groups.as_slice())),
        Some(PropertyValue::Expression(expr)) => expr.try_evaluate(context).map(Cow::Owned),
    }
}

/// Puts `layers`, a frame's placing layers bottom to top, each by its
/// participant, its key and its style, in `order` in the order they place,
/// topmost first, each with its participant, its position and its
/// collision groups, and writes which of those collide to `collisions`.
fn order_layers<'a>(
    layers: impl DoubleEndedIterator<Item = (usize, usize, &'a dyn ErasedLayerStyle)> + ExactSizeIterator,
    update_parameters: &UpdateParameters,
    order: &mut Vec<(usize, PlacingLayer)>,
    collisions: &mut Collisions,
) {
    order.clear();
    let context = EvaluationContext::new(update_parameters.view.zoom())
        .with_global_state(Some(update_parameters.style.global_state()));
    let mut groups = CollisionGroups::new(update_parameters.cross_source_collisions);
    for (position, (participant, key, style)) in layers.rev().enumerate() {
        let named = resolve_collision_groups(style.collision_groups(), &context);
        let group = groups.get(&style.base().source, named);
        order.push((participant, PlacingLayer { key, position, group }));
    }
    groups.collisions(collisions);
}

/// Places `placement`: each of `participants` begins it, places its
/// layers' items, topmost layer first by `order`, after the crossing round
/// in tile mode with its layers of `placing`, and commits it. The layers'
/// collision groups collide as `collisions` says.
fn run(
    mut placement: PlacementState,
    participants: &mut [&mut dyn ErasedPlacement],
    order: &[(usize, PlacingLayer)],
    placing: &[Vec<PlacingLayer>],
    collisions: &Collisions,
    buckets: &dyn LaidBuckets,
) -> PlacementState {
    let Placing { index, inputs, records, tested } = placement.placing();
    let Some(inputs) = inputs else {
        return placement;
    };
    index.set_collisions(collisions);
    let mode = inputs.mode();
    let view = inputs.view();
    {
        let mut cx = PlaceCx { index, view, mode, ground: inputs.ground(), buckets, records, tested };
        for participant in participants.iter_mut() {
            participant.begin(&mut cx);
        }
        if mode == MapMode::Tile {
            for (participant, layers) in participants.iter_mut().zip(placing) {
                if !layers.is_empty() {
                    participant.place_crossing(layers, &mut cx);
                }
            }
        }
        for (participant, layer) in order {
            participants[*participant].place(layer, &mut cx);
        }
    }

    let fade = placement.commit_fade();
    let mut placed = Placed::default();
    for participant in participants.iter_mut() {
        let mut cx = CommitCx { mode, fade, buckets };
        placed |= participant.commit(&mut cx);
    }
    placement.end_commit(placed);
    placement
}

/// A frame's placing layers, bottom to top, as a participant alone gets
/// them, and which of their collision groups collide.
#[cfg(feature = "bench")]
pub struct PlacingLayers {
    layers: Vec<PlacingLayer>,
    collisions: Collisions,
}

#[cfg(feature = "bench")]
impl std::ops::Deref for PlacingLayers {
    type Target = [PlacingLayer];

    fn deref(&self) -> &[PlacingLayer] {
        &self.layers
    }
}

/// The placing layers of `layers`, bottom to top, each by its key and its
/// style, at `update_parameters`.
#[cfg(feature = "bench")]
pub(crate) fn placing_layers(
    layers: &[(usize, Arc<dyn ErasedLayerStyle>)],
    update_parameters: &UpdateParameters,
) -> PlacingLayers {
    let mut order = Vec::new();
    let mut collisions = Collisions::default();
    let layers = layers.iter().map(|(key, style)| (0, *key, &**style));
    order_layers(layers, update_parameters, &mut order, &mut collisions);
    PlacingLayers { layers: order.into_iter().rev().map(|(_, layer)| layer).collect(), collisions }
}

/// A placement of `layers`, the placing layers of `participant` alone,
/// which the benchmarks prepared from `buckets`, in a continuous map after
/// one that placed nothing.
#[cfg(feature = "bench")]
pub(crate) fn place_alone<P: Placement>(
    participant: &mut P,
    layers: &PlacingLayers,
    update_parameters: &UpdateParameters,
    buckets: &dyn LaidBuckets,
) {
    let mut hosted = HostedPlacement { participant: std::mem::take(participant), frame_tiles: Vec::new() };
    let order: Vec<(usize, PlacingLayer)> = layers.iter().rev().map(|layer| (0, *layer)).collect();
    let inputs = PlacementInputs::new(update_parameters, None);
    let prev = PlacementState::new_default();
    let placement = PlacementState::create(inputs, update_parameters.time_point, Some(prev));
    run(placement, &mut [&mut hosted], &order, &[layers.to_vec()], &layers.collisions, buckets);
    *participant = hosted.participant;
}
