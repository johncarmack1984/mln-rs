// GPU uploads, draw-list construction, shared targets, and render passes.

use mln_gfx::gpu::{CompileJob, Gpu, TargetFormats};
use smallvec::SmallVec;

use super::{RenderOrchestrator, SourceContents, layer_source, render_source_in};
use crate::draw::context::Context;
use crate::draw::draws::{ClipLayerDepth, DrawOrder, Group, depth_range_size};
use crate::draw::resources::Resources;
use crate::layer::render_layer::{RenderLayer, SceneGeometry};
use crate::map::MapMode;
use crate::render::clip_masks::ClipMasks;
use crate::render::events::Repaint;
use crate::render::frame::Frame;
use crate::render::layer_composite::LayerComposite;
use crate::render::paint_parameters::PaintParameters;
use crate::render::pass::Pass;
use crate::render::shadow::fit::ShadowFit;
use crate::render::shared_targets::Run;
use crate::render::terrain::{DrapeStacks, Draped};
use crate::render::update_parameters::UpdateParameters;
use crate::source::render_source::UploadStatus;

/// How the map's passes draw a frame's draw groups, as far as their
/// pipelines tell.
#[derive(Clone, Copy)]
pub(crate) struct MapPasses {
    /// The formats of the passes' attachments.
    pub(crate) targets: TargetFormats,
    pub(crate) draw_groups_count: usize,
    /// The 2D draws of the groups at or above this test depth
    /// (`PassCutoffs::depth_test`)...
    pub(crate) depth_test_cutoff: u32,
    /// ...where 2D layers test depth at all: not on the globe nor over
    /// terrain.
    pub(crate) layers_test_depth: bool,
}

impl RenderOrchestrator {
    /// Makes the GPU textures of the tiles' atlas, and uploads what it
    /// queued.
    pub(crate) fn upload_atlas(&mut self, gpu: &mut dyn Gpu, context: &mut Context) {
        self.tile_store.atlas().upload(gpu, context);
        if context.refresh_style_textures(gpu, self.tile_store.images()) {
            self.terrain.redraw_drapes();
        }
    }

    /// Visits the groups of the layers' draws of the frame, in drawing order.
    pub(crate) fn visit_draw_groups<'a>(&'a self, mut visit: impl FnMut(&'a Group)) {
        for layer in &self.layers {
            layer.visit_draw_groups(&mut visit);
        }
    }

    /// Starts compiling the pipelines that the draws of the frame's groups
    /// draw with in the map's passes ([`Group::prepare_pipelines`]), of the
    /// layers that draw there, as `passes` says the passes draw, with those
    /// of the masks of the tiles they clip to.
    pub(crate) fn prepare_pipelines(
        &self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        layer_composite: &mut LayerComposite,
        clip_masks: &mut ClipMasks,
        passes: MapPasses,
        spawn: &mut dyn FnMut(CompileJob),
    ) {
        let mut current_layer = (passes.draw_groups_count as u32).wrapping_sub(1);
        for layer in &self.layers {
            let routed = layer.is_routed();
            layer.visit_draw_groups(&mut |group| {
                if !routed {
                    let layer_depth_test = passes.layers_test_depth && current_layer >= passes.depth_test_cutoff;
                    let targets =
                        group.prepare_pipelines(gpu, context, layer_composite, passes.targets, layer_depth_test, spawn);
                    // The masks draw before the draws of each pass: into the
                    // frame in the opaque one, and where a composited group
                    // draws in the translucent one.
                    if group.stencil_tiles().is_some() {
                        clip_masks.prepare_pipeline(gpu, context, passes.targets, spawn);
                        if targets != passes.targets {
                            clip_masks.prepare_pipeline(gpu, context, targets, spawn);
                        }
                    }
                }
                current_layer = current_layer.wrapping_sub(1);
            });
        }
        if let Some(shadow_targets) = self.shadow_pass.targets() {
            if let Some(group) = self.terrain.shadow_group() {
                group.prepare_pipelines(gpu, context, layer_composite, shadow_targets, false, spawn);
            }
            for layer in &self.layers {
                layer.visit_shadow_group(&mut |group| {
                    group.prepare_pipelines(gpu, context, layer_composite, shadow_targets, false, spawn);
                });
            }
        }
        if self.ground_shadow_pass.is_active() {
            self.ground_shadow_pass.prepare_pipelines(gpu, context, layer_composite, passes.targets, spawn);
        }
    }

    /// Cutoffs for the main map's draw groups: [`PassCutoffs::depth_test`]
    /// counts groups above the lowest unrouted 3D volume layer, and
    /// [`PassCutoffs::opaque_pass`] counts groups above the lowest unrouted
    /// layer that draws 3D volume geometry or bypasses depth testing. Routed
    /// layers still count their group slots in the main pass without
    /// triggering its cutoffs.
    pub(crate) fn pass_cutoffs(&self) -> PassCutoffs {
        pass_cutoffs_of(self.layers.iter().map(|layer| (layer.as_ref(), !layer.is_routed())))
    }

    /// Uploads the GPU objects of the frame's draws: the layers' draw
    /// groups and what draws into their targets, in drawing order, the
    /// globe's depth, the terrain, the sky and the atmosphere.
    pub(crate) fn upload_draws(
        &mut self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        draw_groups_count: usize,
        cutoffs: PassCutoffs,
        clip_layer_depth: bool,
    ) {
        let main_depth_range_size = depth_range_size(draw_groups_count);
        let mut current_layer = (draw_groups_count as u32).wrapping_sub(1);
        for layer in &mut self.layers {
            let mut groups = 0u32;
            layer.visit_draw_groups(&mut |_| groups += 1);
            if !layer.is_routed() {
                let depth = (clip_layer_depth && groups > 0 && current_layer >= cutoffs.depth_test)
                    .then_some(ClipLayerDepth { depth_range_size: main_depth_range_size, current_layer });
                layer.upload(gpu, context, depth);
            }
            for _ in 0..groups {
                current_layer = current_layer.saturating_sub(1);
            }
        }
        for run_index in 0..self.shared.order().len() {
            let Run::Shared(target) = self.shared.order()[run_index] else { continue };
            let (groups, target_cutoffs) = shared_target_plan(&self.shared, &self.layers, target);
            let target_depth_range_size = depth_range_size(groups as usize);
            let writers: SmallVec<[usize; 8]> = self.shared.writers(target).collect();
            let mut target_layer = groups.wrapping_sub(1);
            for index in writers {
                let layer = &mut self.layers[index];
                let mut layer_groups = 0u32;
                layer.visit_draw_groups(&mut |_| layer_groups += 1);
                let depth =
                    (clip_layer_depth && layer_groups > 0 && target_layer >= target_cutoffs.depth_test).then_some(
                        ClipLayerDepth { depth_range_size: target_depth_range_size, current_layer: target_layer },
                    );
                layer.upload(gpu, context, depth);
                for _ in 0..layer_groups {
                    target_layer = target_layer.saturating_sub(1);
                }
            }
        }
        self.globe_depth_pass.upload(gpu, context);
        self.ground_shadow_pass.upload(gpu, context);
        self.terrain.upload(gpu, context);
        if let Some(sky) = self.sky_pass.sky() {
            sky.upload(gpu, context);
        }
        if let Some(atmosphere) = self.sky_pass.atmosphere() {
            atmosphere.upload(gpu, context);
        }
    }

    /// Whether the main pass can suspend or restart mid-pass (requiring backed,
    /// non-transient MSAA attachments), and whether any `frame_depth`
    /// composited group can restart for stencil clears.
    pub(crate) fn main_pass_msaa_backing(
        &self,
        has_depth_stencil: bool,
        stencil_clear: mln_gfx::gpu::StencilClearMethod,
    ) -> (bool, bool) {
        let new_pass_clears = has_depth_stencil && stencil_clear == mln_gfx::gpu::StencilClearMethod::NewPass;
        let mut main_needs_backing = false;
        let mut has_frame_depth_composite = false;
        let mut stencil_budget = 0usize;
        for layer in &self.layers {
            if !layer.is_routed() {
                layer.visit_draw_groups(&mut |group| {
                    if let Some((_, composite)) = group.composited() {
                        main_needs_backing = true;
                        if composite.frame_depth {
                            has_frame_depth_composite = true;
                        }
                    }
                    if new_pass_clears {
                        stencil_budget = stencil_budget.saturating_add(group.stencil_budget());
                        if stencil_budget > PaintParameters::MAX_STENCIL_VALUE {
                            main_needs_backing = true;
                        }
                    }
                });
            }
        }
        // Frame-depth composites inherit the main pass's stencil allocator, so
        // cumulative frame stencil usage > 255 on `NewPass` can restart them.
        let composite_needs_backing =
            new_pass_clears && has_frame_depth_composite && stencil_budget > PaintParameters::MAX_STENCIL_VALUE;
        (main_needs_backing, composite_needs_backing)
    }

    /// Accounts for the main map pass's unrouted draw groups in `state`.
    pub(crate) fn account_main_pass_groups(
        &self,
        parameters: &PaintParameters<'_>,
        has_depth_stencil: bool,
        state: &mut crate::render::paint_parameters::PassState,
    ) {
        let new_pass_clears =
            has_depth_stencil && parameters.context.caps().stencil_clear == mln_gfx::gpu::StencilClearMethod::NewPass;
        let mut stencil_budget = 0;
        for layer in &self.layers {
            if !layer.is_routed() {
                layer.visit_draw_groups(&mut |group| {
                    state.account_group(
                        group,
                        parameters.layer_composite.as_deref(),
                        &mut stencil_budget,
                        new_pass_clears,
                    );
                });
            }
        }
    }

    /// Draws the pass's draws of the layers' draw groups into the open pass
    /// of `gpu`, the context's, in `order`, each at the depth of
    /// `parameters.pass_state.current_layer`, which `order` steps after each
    /// group. The translucent pass draws each stack's surface under the
    /// stack's first layer, where it draws in the frame.
    pub(crate) fn render_draw_groups(
        &mut self,
        gpu: &mut dyn Gpu,
        parameters: &mut PaintParameters<'_>,
        order: DrawOrder,
    ) {
        match order {
            DrawOrder::BottomUp if parameters.pass_state.pass == Pass::Translucent => {
                let mut starts = self.stacks.starts().enumerate().peekable();
                let shadow = self.stacks.is_empty() && self.ground_shadow_pass.is_active();
                let mut pending = SmallVec::<[&mut Group; 4]>::new();
                for (index, layer) in self.layers.iter_mut().enumerate() {
                    if let Some((stack, _)) = starts.next_if(|&(_, start)| start as usize == index) {
                        self.terrain.render(stack, gpu, parameters);
                    }
                    if shadow && index == self.ground_shadow_pass.before_layer() {
                        self.ground_shadow_pass.render(gpu, parameters);
                    }

                    // A casing and the stroke over it must test the same
                    // depth. Commit their depths together when a later
                    // volume needs to know which fragments they hide.
                    if !pending.is_empty()
                        && layer.geometry() == SceneGeometry::Volume
                        && layer.is_renderable()
                        && !layer.is_routed()
                    {
                        for depth in pending.drain(..) {
                            depth.render(gpu, parameters);
                        }
                    }
                    layer.render(gpu, parameters, order, false);
                    if layer.base().writes_late_depth
                        && layer.is_renderable()
                        && let Some(depth) = &mut layer.main_group().late_depth
                    {
                        pending.push(depth);
                    }
                }
            }
            DrawOrder::BottomUp => {
                for layer in &mut self.layers {
                    layer.render(gpu, parameters, order, false);
                }
            }
            DrawOrder::TopDown => {
                for layer in self.layers.iter_mut().rev() {
                    layer.render(gpu, parameters, order, false);
                }
            }
        }
    }

    /// Renders all shadow-casting layers into the frame's depth-only shadow map
    /// pass, if shadows are active.
    pub(crate) fn render_shadows(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>) {
        let Some(pass) = self.shadow_pass.pass(gpu, parameters.context) else {
            return;
        };
        // Full [0, 1] depth range and translucent-only selection so both opaque
        // and translucent casters render in a single depth-only pass.
        let (near_scissor, far_scissor) = crate::render::shadow::ShadowPass::atlas_scissors(pass.size);
        let mut state = crate::render::paint_parameters::PassState::new(
            Pass::Translucent,
            crate::render::paint_parameters::LayerDepthLayout::default(),
            near_scissor,
        );
        state.opaque_pass_cutoff = u32::MAX;
        if let Err(error) = parameters.with_pass(gpu, pass, state, |gpu, parameters| {
            if let Some(group) = self.terrain.shadow_group_mut() {
                group.render_cascade(gpu, parameters, false);
            }
            for layer in &mut self.layers {
                layer.render_shadows(gpu, parameters, false);
            }
            if let Some(far_scissor) = far_scissor {
                parameters.pass_state.scissor_rect = far_scissor;
                if let Some(group) = self.terrain.shadow_group_mut() {
                    group.render_cascade(gpu, parameters, true);
                }
                for layer in &mut self.layers {
                    layer.render_shadows(gpu, parameters, true);
                }
            }
        }) {
            self.shadow_pass.invalidate();
            parameters.context.fail(format!("Rendering the shadow map pass failed: {error}"));
        } else {
            self.shadow_pass.finish_pass();
        }
    }

    /// Draws what the frame draws before its passes, outside any pass of
    /// `gpu`, the context's: the layers' draws into their own targets and
    /// what they do with the frame's commands before the passes, bottom to
    /// top, and the passes of the shared targets that layers draw into or
    /// read, each where the frame's routes order it.
    pub(crate) fn before_passes(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>) {
        if self.shared.order().is_empty() {
            for layer in &mut self.layers {
                layer.before_passes(gpu, parameters);
            }
            return;
        }
        for index in 0..self.shared.order().len() {
            match self.shared.order()[index] {
                Run::Own(layer) => self.layers[layer].before_passes(gpu, parameters),
                Run::Shared(target) => self.render_shared_target(gpu, parameters, target),
            }
        }
    }

    /// Draws the pass of the shared target at `target`: the draws of the
    /// layers routed into it, as the frame draws its layers, in the opaque
    /// pass and then the translucent one, with a depth and stencil of the
    /// targets' own.
    fn render_shared_target(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>, target: usize) {
        let pass = match self.shared.pass(gpu, parameters.context, target) {
            Ok(pass) => pass,
            Err(error) => {
                parameters.context.fail(format!("Beginning a shared target's pass failed: {error}"));
                return;
            }
        };
        let target_size = pass.size;
        let RenderOrchestrator { shared, layers, .. } = self;
        let (groups, cutoffs) = shared_target_plan(shared, layers, target);
        let writers: SmallVec<[usize; 8]> = shared.writers(target).collect();
        let scissor_rect = parameters.frame_scissor_in(target_size);
        let mut state = crate::render::paint_parameters::PassState::new(
            Pass::Opaque,
            crate::render::paint_parameters::LayerDepthLayout::for_groups(
                groups as usize,
                parameters.needs_horizon_depth_span(),
            ),
            scissor_rect,
        );
        state.depth_test_cutoff = cutoffs.depth_test;
        state.opaque_pass_cutoff = cutoffs.opaque_pass;
        let new_pass_clears = pass.targets.depth_stencil.is_some()
            && parameters.context.caps().stencil_clear == mln_gfx::gpu::StencilClearMethod::NewPass;
        let scaled_composited: Vec<_> = if target_size == parameters.renderable_size {
            Vec::new()
        } else {
            let mut composited = Vec::new();
            for &index in &writers {
                layers[index].visit_draw_groups(&mut |group| {
                    composited.extend(group.composited());
                });
            }
            composited
        };
        let run = |gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>| {
            let mut stencil_budget = 0;
            for &index in &writers {
                layers[index].visit_draw_groups(&mut |group| {
                    state.account_group(
                        group,
                        parameters.layer_composite.as_deref(),
                        &mut stencil_budget,
                        new_pass_clears,
                    );
                });
            }
            if let Err(error) = parameters.with_pass(gpu, pass, state, |gpu, parameters| {
                parameters.pass_state.pass = Pass::Opaque;
                if parameters.view().is_globe() {
                    parameters.pass_state.current_layer = groups.wrapping_sub(1);
                    for &index in &writers {
                        layers[index].render(gpu, parameters, DrawOrder::BottomUp, true);
                    }
                } else {
                    parameters.pass_state.current_layer = 0;
                    for &index in writers.iter().rev() {
                        layers[index].render(gpu, parameters, DrawOrder::TopDown, true);
                    }
                }
                parameters.pass_state.pass = Pass::Translucent;
                parameters.pass_state.current_layer = groups.wrapping_sub(1);
                for &index in &writers {
                    layers[index].render(gpu, parameters, DrawOrder::BottomUp, true);
                }
            }) {
                parameters.context.fail(format!("Rendering a shared target's pass failed: {error}"));
            }
        };
        if scaled_composited.is_empty() {
            run(gpu, parameters);
        } else {
            let composite = shared.layer_composite(target);
            composite.update(
                gpu,
                parameters.context,
                crate::render::layer_composite::CompositeFrame {
                    size: target_size,
                    formats: None,
                    copy_for_alpha: false,
                    sample_count: 1,
                    transient_msaa: true,
                    allow_frame_depth: false,
                },
                &scaled_composited,
            );
            let mut target_params = parameters.with_layer_composite(composite);
            run(gpu, &mut target_params);
        }
    }

    /// Readies the buckets of the frame's sources for the frame's draws.
    pub(crate) fn upload_sources(&mut self, gpu: &mut dyn Gpu, context: &mut Context, still: bool) -> bool {
        let mut ready = true;
        let mut terrain_dirty = false;
        for (style_source, source) in self.sources_by_id.iter().zip(&mut self.render_sources) {
            let Some(source) = source else { continue };
            if !source.is_enabled() {
                continue;
            }
            match source.upload(gpu, &mut self.tile_store, context) {
                UploadStatus::Pending => ready = false,
                UploadStatus::Updated { .. } => terrain_dirty = true,
                UploadStatus::Failed(reason) if still => {
                    context.fail(format!("Source {:?} failed: {reason}", style_source.id()));
                }
                UploadStatus::Failed(_) | UploadStatus::Unchanged => {}
            }
        }
        if terrain_dirty {
            self.terrain.redraw_drapes();
        }
        ready
    }

    /// Compares this frame's draw-wide inputs against the previous frame and
    /// advances the corresponding epochs in `self.draw_epochs`.
    fn advance_draw_epochs(&mut self, paint_parameters: &PaintParameters<'_>) {
        let pixel_ratio_bits = paint_parameters.pixel_ratio.to_bits();
        let current_ground = paint_parameters.ground.as_ref().map(|ground| {
            (std::sync::Arc::downgrade(ground.elevation()), ground.depth().map(crate::draw::store::Shared::key))
        });
        let same_ground = |prev: &Option<(
            std::sync::Weak<crate::render::terrain::TerrainElevation>,
            Option<crate::draw::store::TextureKey>,
        )>| {
            match (prev, paint_parameters.ground.as_ref()) {
                (None, None) => true,
                (Some((prev_elev, prev_depth)), Some(ground)) => {
                    *prev_depth == ground.depth().map(crate::draw::store::Shared::key)
                        && prev_elev.upgrade().is_some_and(|elev| std::sync::Arc::ptr_eq(&elev, ground.elevation()))
                }
                _ => false,
            }
        };
        let current_shadow_epoch = paint_parameters.shadow.as_ref().map_or(0, |shadow| shadow.epoch());
        if let Some(prev) = &mut self.draw_frame_state {
            if prev.view != *paint_parameters.view()
                || prev.pixel_ratio_bits != pixel_ratio_bits
                || prev.renderable_size != paint_parameters.renderable_size
                || prev.camera_moving != paint_parameters.camera_moving
                || prev.terrain != paint_parameters.terrain
                || prev.composites_with_frame_depth != paint_parameters.composites_with_frame_depth
            {
                self.draw_epochs.base = self.draw_epochs.base.wrapping_add(1);
                prev.view = paint_parameters.view().clone();
                prev.pixel_ratio_bits = pixel_ratio_bits;
                prev.renderable_size = paint_parameters.renderable_size;
                prev.camera_moving = paint_parameters.camera_moving;
                prev.terrain = paint_parameters.terrain;
                prev.composites_with_frame_depth = paint_parameters.composites_with_frame_depth;
            }
            if !same_ground(&prev.ground) {
                self.draw_epochs.ground = self.draw_epochs.ground.wrapping_add(1);
                prev.ground = current_ground;
            }
            if prev.shadow_epoch != current_shadow_epoch {
                self.draw_epochs.shadow = self.draw_epochs.shadow.wrapping_add(1);
                prev.shadow_epoch = current_shadow_epoch;
            }
        } else {
            self.draw_epochs.base = self.draw_epochs.base.wrapping_add(1);
            self.draw_epochs.ground = self.draw_epochs.ground.wrapping_add(1);
            self.draw_epochs.shadow = self.draw_epochs.shadow.wrapping_add(1);
            self.draw_frame_state = Some(super::DrawFrameState {
                view: paint_parameters.view().clone(),
                pixel_ratio_bits,
                renderable_size: paint_parameters.renderable_size,
                camera_moving: paint_parameters.camera_moving,
                terrain: paint_parameters.terrain,
                composites_with_frame_depth: paint_parameters.composites_with_frame_depth,
                ground: current_ground,
                shadow_epoch: current_shadow_epoch,
            });
        }
    }

    /// Makes the draws of the layers the frame draws, of the terrain, and of
    /// the sky and globe depth passes. Over terrain, the layers that drape
    /// over it make theirs in the terrain's drapes rather than in the frame,
    /// and those that stand on it stand on the frame's ground, whose depth
    /// draws first where a layer reads it.
    ///
    /// Returns the repaint request raised by layers during draw preparation
    /// in continuous mode.
    pub(crate) fn update_layer_draws(
        &mut self,
        gpu: &mut dyn Gpu,
        update_parameters: &UpdateParameters,
        paint_parameters: &mut PaintParameters<'_>,
        frame: &Frame,
    ) -> Repaint {
        let continuous = update_parameters.mode == MapMode::Continuous;
        let mut prepared = Repaint::Idle;
        let size = paint_parameters.renderable_size;
        let pixel_ratio = paint_parameters.pixel_ratio;
        self.shared.begin_frame(&mut Resources::new(gpu, paint_parameters.context), &self.routing, size, pixel_ratio);
        let routes = self.shared.is_active();
        if routes {
            for &index in &frame.layers {
                let layer = &mut *self.layers[index as usize];
                let route = self.shared.route(&self.routing, index as usize, layer);
                layer.set_route(route);
            }
        }
        // A layer stands on the ground in its shared target as on the map,
        // since a target is of the frame's size and projection.
        let layers = || frame.layers.iter().map(|&index| &*self.layers[index as usize]);
        let stands = frame.terrain && layers().any(|layer| layer.terrain().stands());
        let fogs = paint_parameters.fog.covers();
        let reads_depth = layers().any(|layer| layer.terrain().reads_ground_depth(fogs));
        paint_parameters.ground = self.terrain.update_ground(paint_parameters, stands, reads_depth);

        let has_layer_casters = layers().any(RenderLayer::casts_shadow);
        let shadow_wanted = update_parameters.mode != MapMode::Tile
            && *paint_parameters.light.shadow_intensity.uniform() > 0.0
            && *paint_parameters.light.intensity.uniform() > 0.0
            && (frame.terrain || has_layer_casters);
        let content_elevation_m = if shadow_wanted {
            let (mut content, raised) = self.content_elevation(frame);
            for source in frame
                .layers
                .iter()
                .filter_map(|&index| self.layer_source_index.get(index as usize).copied().flatten())
                .filter_map(|src| self.render_sources.get(src)?.as_ref()?.tiles())
                .filter_map(|key| self.tile_store.source(key))
            {
                content.max = content.max.max(source.max_content_elevation());
            }
            ShadowFit::receiver_bounds(paint_parameters.view(), content, raised)
        } else {
            (0.0, 0.0)
        };
        paint_parameters.shadow = self.shadow_pass.update(
            paint_parameters.context,
            paint_parameters.view(),
            paint_parameters.light,
            &paint_parameters.transform_params.proj_matrix,
            paint_parameters.renderable_size,
            self.terrain.ground().map(std::sync::Arc::as_ref),
            content_elevation_m,
            has_layer_casters,
            shadow_wanted,
        );

        self.advance_draw_epochs(paint_parameters);
        paint_parameters.draw_epochs = self.draw_epochs;
        // Whether a 3D layer draws before the terrain's first surface, which
        // writes the depth of the ground and of the planet.
        let mut needs_depth = false;
        let mut surface = false;
        let mut contents = SourceContents::default();
        for &index in &frame.layers {
            let index = index as usize;
            // Over terrain, a layer that drapes draws nothing onto the frame,
            // and its tile values draw in the drapes.
            let drapes = frame.terrain && self.layers[index].terrain().drapes();
            let route = if routes { self.layers[index].base().route } else { None };
            if drapes && route.is_none() {
                self.layers[index].remove_frame_draws();
                surface = true;
                continue;
            }
            let empty_found = self.layers[index].found().is_some_and(|found| found.is_empty());
            let layer_source = if empty_found {
                None
            } else {
                layer_source(
                    self.layer_source_index.get(index).copied().flatten(),
                    &self.render_sources,
                    &self.tile_store,
                    &self.found_tiles,
                    &mut contents,
                )
            };
            let render_layer = &mut self.layers[index];
            let scaled_target = route
                .map(|target| self.shared.size(target))
                .filter(|&target_size| target_size != paint_parameters.renderable_size);
            if routes {
                self.shared.begin_layer(index, route);
            }
            let stores = crate::layer::render_layer::FrameStores {
                images: self.tile_store.images(),
                atlas: self.tile_store.atlas_ref(),
                placements: &self.placements,
            };
            paint_parameters.shared_target_size = scaled_target;
            render_layer.update_draws(gpu, paint_parameters, layer_source, &mut self.shared, stores);
            paint_parameters.shared_target_size = None;
            if continuous {
                prepared = prepared.merge(render_layer.repaint());
            }
            if routes && !self.shared.end_layer(render_layer.id()) {
                // The layer draws on the map as it would unrouted: over
                // terrain, one that drapes draws in the drapes.
                render_layer.set_route(None);
                if drapes {
                    render_layer.remove_frame_draws();
                    surface = true;
                    continue;
                }
                if scaled_target.is_some() {
                    render_layer.update_draws(gpu, paint_parameters, layer_source, &mut self.shared, stores);
                }
            }
            // The surface that shows what a layer draws onto the ground
            // draws under it, where no stack started before.
            surface = surface || (frame.terrain && !render_layer.is_routed() && render_layer.draws_on_ground());
            needs_depth = needs_depth || (render_layer.geometry().uses_scene_depth() && !surface);
        }
        if routes {
            self.shared.finish_frame();
        }
        if paint_parameters.shadow.is_some() {
            let mut casters = SmallVec::new();
            for layer in &self.layers {
                layer.visit_shadow_group(&mut |group| {
                    if group.draws() {
                        casters.push(group.caster_revision());
                    }
                });
            }
            let terrain = self.terrain.ground().map(|ground| ground.id());
            if !self.shadow_pass.set_casters(terrain, casters) {
                paint_parameters.shadow = None;
            }
        }
        self.stacks = if frame.terrain {
            let layers = &mut self.layers;
            let light = paint_parameters.light;
            let draped = |&index: &u32| {
                let layer = &mut layers[index as usize];
                // A routed layer draws in its shared target's pass, in no
                // stack.
                if layer.base().route.is_some() {
                    return None;
                }
                if layer.draws_on_ground() {
                    return Some((index, Some(Draped::OnGround)));
                }
                let draped = layer.terrain().drapes().then(|| {
                    let mix = light.resolved_ground_lighting_mix(
                        layer.lighting_mix().unwrap_or(mln_style::interpolate::NO_NUMBER),
                    );
                    if layer.surface_shading(&paint_parameters.frame()).is_some() {
                        Draped::Lit(mix)
                    } else if layer.blends() {
                        Draped::Blends(mix)
                    } else {
                        Draped::Plain(mix)
                    }
                });
                Some((index, draped))
            };
            DrapeStacks::of(frame.layers.iter().filter_map(draped))
        } else {
            DrapeStacks::default()
        };
        let (sources_by_id, render_sources, tile_store) = (&self.sources_by_id, &self.render_sources, &self.tile_store);
        self.terrain.update_dems(paint_parameters, |id| {
            tile_store.source(render_source_in(sources_by_id, render_sources, id)?.tiles()?)
        });
        if let Some(drapes) = self.terrain.begin_drapes(paint_parameters, self.stacks.len()) {
            let mut contents = SourceContents::default();
            for stack in 0..self.stacks.len() {
                let lit = self.stacks.lit_layer(stack).is_some();
                let blend_light = self.stacks.lights_before_blending(stack).then(|| {
                    let light = paint_parameters.light;
                    let [r, g, b] =
                        crate::render::light::GroundLight::of(light, paint_parameters.view()).flat_factor(1.0);
                    [r, g, b, *light.ground_lighting_mix.uniform()]
                });
                for index in self.stacks.layers(stack) {
                    let index = *index as usize;
                    let layer_source = layer_source(
                        self.layer_source_index.get(index).copied().flatten(),
                        &self.render_sources,
                        &self.tile_store,
                        &self.found_tiles,
                        &mut contents,
                    );
                    drapes.key_layer(stack, &*self.layers[index], layer_source, lit, blend_light);
                }
            }
            let allow_defer = update_parameters.mode == MapMode::Continuous && update_parameters.still_image.is_none();
            drapes.choose(
                paint_parameters,
                update_parameters.style.global_state(),
                update_parameters.time_point,
                allow_defer,
            );
            for stack in 0..self.stacks.len() {
                for index in self.stacks.layers(stack) {
                    let index = *index as usize;
                    let layer_source = layer_source(
                        self.layer_source_index.get(index).copied().flatten(),
                        &self.render_sources,
                        &self.tile_store,
                        &self.found_tiles,
                        &mut contents,
                    );
                    let render_layer = &mut *self.layers[index];
                    let stores = crate::layer::render_layer::FrameStores {
                        images: self.tile_store.images(),
                        atlas: self.tile_store.atlas_ref(),
                        placements: &self.placements,
                    };
                    drapes.update_layer(stack, gpu, paint_parameters, render_layer, layer_source, stores);
                    if continuous {
                        prepared = prepared.merge(render_layer.repaint());
                    }
                }
            }
            drapes.finish_update(paint_parameters.context);
        }
        self.sky_pass.update(gpu, paint_parameters, frame.sky.as_ref());
        // Where the terrain's surface draws, its depth is the planet's: a
        // sea-level planet would hide the ground below sea level and the
        // drawn ground's limb. The 3D layers before the first surface stand
        // behind the surface's depth, drawn first.
        let needs_globe_depth = (needs_depth || self.sky_pass.has_atmosphere()) && !surface;
        let globe_cover = self.globe_depth_pass.update(
            gpu,
            paint_parameters.context,
            paint_parameters.view(),
            update_parameters,
            needs_globe_depth,
        );
        self.ground_shadow_pass.update(
            gpu,
            paint_parameters,
            update_parameters,
            frame.background_lighting_mix,
            &mut self.layers,
            &globe_cover,
        );
        let ground = paint_parameters.ground.as_ref().is_some_and(|ground| ground.depth().is_some());
        self.terrain.update_draws(
            gpu,
            paint_parameters,
            &self.stacks,
            &mut self.layers,
            (needs_depth && surface, ground),
        );
        prepared
    }
}

/// Counts draw groups and computes pass cutoffs for the writers routed into
/// shared `target`.
fn shared_target_plan(
    shared: &crate::render::shared_targets::SharedTargets,
    layers: &[Box<dyn RenderLayer>],
    target: usize,
) -> (u32, PassCutoffs) {
    let mut groups = 0u32;
    for index in shared.writers(target) {
        layers[index].visit_draw_groups(&mut |_| groups += 1);
    }
    let cutoffs = pass_cutoffs_of(shared.writers(target).map(|index| (&*layers[index], true)));
    (groups, cutoffs)
}

/// Layer-index cutoffs for a pass's draw groups.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PassCutoffs {
    /// Draw groups above the lowest active 3D volume layer, which draw without
    /// sublayer depth testing.
    pub(crate) depth_test: u32,
    /// Draw groups above the lowest active layer that draws 3D volume geometry,
    /// bypasses depth testing (`Depth::Off`) or is lent the pass
    /// ([`LendAt::Pass`](crate::draw::draws::LendAt::Pass)), which draw in the
    /// translucent pass rather than ahead of it in the opaque pass.
    pub(crate) opaque_pass: u32,
}

/// Steps `cutoff`, the count of draw groups above the lowest that ends the
/// opaque pass's reach ([`PassCutoffs::opaque_pass`]), past a group, which
/// starts the count where it `ends` the reach and none did below it.
pub(crate) fn step_opaque_cutoff(cutoff: &mut Option<u32>, ends: bool) {
    match cutoff {
        Some(above) => *above += 1,
        None if ends => *cutoff = Some(0),
        None => {}
    }
}

/// Computes [`PassCutoffs`] for `layers`, where each `(layer, active)` pair
/// tells whether `layer` actually draws in this pass. Inactive (routed-away)
/// layers still advance an already-triggered cutoff by their group count
/// because `draws.skip` steps `current_layer` past their slots, but they do
/// not trigger cutoffs for this pass.
fn pass_cutoffs_of<'a>(layers: impl IntoIterator<Item = (&'a dyn RenderLayer, bool)>) -> PassCutoffs {
    let mut depth_test: Option<u32> = None;
    let mut opaque_pass: Option<u32> = None;
    for (layer, active) in layers {
        let mut groups = 0u32;
        layer.visit_draw_groups(&mut |group| {
            groups += 1;
            step_opaque_cutoff(&mut opaque_pass, active && group.bypasses_depth());
        });
        let volume = active && layer.geometry().uses_scene_depth();
        match &mut depth_test {
            Some(above) => *above += groups,
            None if groups > 0 && volume => depth_test = Some(0),
            None => {}
        }
        // The lent pass draws after the layer's main group, which still draws
        // in the opaque pass.
        if (volume || active && layer.lends_in_pass()) && groups > 0 && opaque_pass.is_none() {
            opaque_pass = Some(0);
        }
    }
    PassCutoffs { depth_test: depth_test.unwrap_or(0), opaque_pass: opaque_pass.unwrap_or(0) }
}
