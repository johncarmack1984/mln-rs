use std::num::NonZeroU8;
use std::rc::Rc;

use glam::{DMat4, DVec4};
use mln_gfx::gpu::{
    ColorAttachment, DepthStencilAttachment, Gpu, GpuError, LoadOp, PassDesc, Scissor, StencilClearMethod, StoreOp,
    TargetFormats,
};
use mln_gfx::shaders::layer_ubo::GlobalPaintParamsUBO;
use mln_gfx::stencil_mode::Test;
use mln_gfx::types::{CompareFunction, StencilOpType};
use mln_gfx::{DepthMaskType, DepthMode, Size, StencilMode};
use mln_style::collections::{VecMap, VecSet};
use mln_style::constants::EXTENT;
use mln_style::light::LightPaint;
use mln_style::sky::SkyPaint;
use mln_style::time::Instant;

use crate::camera::{ProjectionData, View};
use crate::draw::context::Context;
use crate::draw::draws::{DrawsInto, LayerFrame, SubLayer};
use crate::draw::identity::SimpleIdentity;
use crate::draw::projection::TileProjections;
use crate::placement::TestedShape;
use crate::render::clip_masks::ClipMasks;
use crate::render::fog::{self, Fog};
use crate::render::frame::Frame;
use crate::render::layer_composite::LayerComposite;
use crate::render::pass::Pass;
use crate::render::shadow::FrameShadow;
use crate::render::terrain::FrameGround;
use crate::tile::UnwrappedTileID;

/// A draw group drawing into the layer composite's texture, from
/// [`PaintParameters::begin_composited`] to
/// [`PaintParameters::end_composited`], which every group that begins must
/// reach.
#[must_use = "a composited draw group ends with `PaintParameters::end_composited`"]
pub(crate) struct Composited {
    group: SimpleIdentity,
    /// The frame's pass, which resumes after the group's draws.
    frame: OpenPass,
    /// Whether the texture's pass began.
    began: bool,
    /// Whether the group drew with its own depth/stencil rather than the
    /// frame's (so the resumed frame pass clears stencil instead of loading it).
    own_stencil: bool,
    /// Saved suspension/restart counts of the suspended outer pass.
    outer_composites: usize,
    outer_frame_depth_composites: usize,
    outer_backdrop_composites: usize,
    outer_restarts_stencil: bool,
    unended: Unended,
}

/// Checks, in debug builds, that a [`Composited`] reaches
/// [`PaintParameters::end_composited`], which forgets it: dropping a group
/// that didn't would leave the frame's pass ended and its stencil lost.
struct Unended;

impl Drop for Unended {
    fn drop(&mut self) {
        debug_assert!(std::thread::panicking(), "a composited draw group ended without `end_composited`");
    }
}

impl Composited {
    /// Whether the group draws: false where the texture's pass didn't
    /// begin.
    #[must_use]
    pub(crate) fn draws(&self) -> bool {
        self.began
    }
}

pub(crate) struct TransformParameters {
    pub(crate) proj_matrix: DMat4,
    pub(crate) aligned_proj_matrix: DMat4,
    pub(crate) near_clipped_proj_matrix: DMat4,
    /// Largest visible clip w for this projection. Orthographic drapes
    /// have w = 1 regardless of the map camera's pitch.
    max_clip_w: f32,
    pub(crate) view: View,
    /// The pixel scale that the draws size what they size in pixels at
    /// ([`Projection::pixel_scale`]): `view`'s, or in a drape over the globe
    /// the globe's.
    ///
    /// [`Projection::pixel_scale`]: crate::camera::Projection::pixel_scale
    pub(crate) pixel_scale: f64,
    /// The projections of tiles in `view` that layers asked for.
    pub(crate) tile_projections: TileProjections,
}

impl TransformParameters {
    pub(crate) fn new(view: &View) -> Self {
        let state = view.clone();
        // Update the default matrices to the current viewport dimensions.
        let near_z = state.horizon_near_z();
        let proj_matrix = state.projection_matrix_with(near_z, false);

        // Also compute a projection matrix that aligns with the current pixel
        // grid, taking into account odd viewport sizes.
        let aligned_proj_matrix = state.projection_matrix_with(near_z, true);

        let near_clipped_proj_matrix = state.projection_matrix_with(state.volume_near_z(), false);

        TransformParameters {
            proj_matrix,
            aligned_proj_matrix,
            near_clipped_proj_matrix,
            max_clip_w: state.far_z() as f32,
            pixel_scale: state.projection().pixel_scale(&state),
            view: state,
            tile_projections: TileProjections::default(),
        }
    }

    /// The transform of a drape of the tile `tile` in `view`'s map, which
    /// draws the map's layers into the tile's texture: an orthographic
    /// projection of the tile's square of the world, in pixels at the
    /// view's scale, onto the whole target, the tile's north edge at clip
    /// y = 1, every depth at clip z = 0. The view stays `view`, so zoom and
    /// bearing are its own; `pixel_scale` is that of the map the drape
    /// shows on, the globe's where `view` is its Mercator camera.
    pub(crate) fn for_drape(view: &View, pixel_scale: f64, tile: &UnwrappedTileID) -> Self {
        // The tile's square of the world: its corner, and its side.
        let tile_matrix = view.tile_matrix(tile);
        let (x, y) = (tile_matrix.w_axis.x, tile_matrix.w_axis.y);
        let side = tile_matrix.x_axis.x * f64::from(EXTENT);
        let proj_matrix = DMat4::from_cols(
            DVec4::new(2.0 / side, 0.0, 0.0, 0.0),
            DVec4::new(0.0, -2.0 / side, 0.0, 0.0),
            DVec4::ZERO,
            DVec4::new(-1.0 - 2.0 * x / side, 1.0 + 2.0 * y / side, 0.0, 1.0),
        );
        TransformParameters {
            proj_matrix,
            aligned_proj_matrix: proj_matrix,
            near_clipped_proj_matrix: proj_matrix,
            max_clip_w: 1.0,
            view: view.clone(),
            pixel_scale,
            tile_projections: TileProjections::default(),
        }
    }

    /// The projection of the tile `tile_id`, with the projection matrix
    /// aligned to the pixel grid or not.
    #[must_use]
    pub(crate) fn projection_data_for_tile(&self, tile_id: &UnwrappedTileID, aligned: bool) -> ProjectionData {
        self.view.projection_data_with(tile_id, if aligned { &self.aligned_proj_matrix } else { &self.proj_matrix })
    }
}

/// Where a draw draws in the open pass: the pass's attachments' formats, and
/// the scissor rect within them, which covers some of them.
#[derive(Clone, Copy)]
pub(crate) struct DrawTarget {
    pub(crate) targets: TargetFormats,
    pub(crate) scissor: Scissor,
}

/// Per-pass mutable state scoped to one open GPU render pass.
pub(crate) struct PassState {
    open_pass: Option<OpenPass>,
    /// Remaining composited draw groups that will suspend and resume this pass.
    remaining_composites: usize,
    /// Remaining composited draw groups that load the frame's own depth and
    /// stencil attachments (`LayerComposite::draws_with_frame_depth`).
    remaining_frame_depth_composites: usize,
    /// Remaining composited draw groups that read a backdrop copy of the frame
    /// (`LayerComposite::reads_backdrop_group`).
    remaining_backdrop_composites: usize,
    /// Whether a `StencilClearMethod::NewPass` restart can occur inside this
    /// pass.
    restarts_for_stencil: bool,
    pub(crate) pass: Pass,
    pub(crate) current_layer: u32,
    pub(crate) depth_layout: LayerDepthLayout,
    /// The number of draw groups above the lowest active 3D volume layer,
    /// which draw without sublayer depth testing
    /// ([`RenderOrchestrator::pass_cutoffs`](crate::render::orchestrator::RenderOrchestrator::pass_cutoffs)).
    pub(crate) depth_test_cutoff: u32,
    /// The number of draw groups above the lowest active layer that draws 3D
    /// volume geometry or bypasses depth testing (`Depth::Off`), which draw in
    /// the translucent pass rather than ahead of it in the opaque pass
    /// ([`RenderOrchestrator::pass_cutoffs`](crate::render::orchestrator::RenderOrchestrator::pass_cutoffs)).
    pub(crate) opaque_pass_cutoff: u32,
    pub(crate) scissor_rect: Scissor,
    /// The stencil value of each tile whose mask the stencil buffer holds.
    tile_clipping_mask_ids: VecMap<UnwrappedTileID, NonZeroU8>,
    /// Next free stencil value (`1..=255`), or `None` once `255` has been used.
    next_stencil_id: Option<NonZeroU8>,
}

impl PassState {
    /// A fresh pass state with no mid-pass compositing or stencil-clear
    /// restarts.
    #[must_use]
    pub(crate) fn new(pass: Pass, depth_layout: LayerDepthLayout, scissor_rect: Scissor) -> Self {
        PassState {
            open_pass: None,
            remaining_composites: 0,
            remaining_frame_depth_composites: 0,
            remaining_backdrop_composites: 0,
            restarts_for_stencil: false,
            pass,
            current_layer: 0,
            depth_layout,
            depth_test_cutoff: 0,
            opaque_pass_cutoff: 0,
            scissor_rect,
            tile_clipping_mask_ids: VecMap::new(),
            next_stencil_id: Some(NonZeroU8::MIN),
        }
    }

    fn reset_stencil(&mut self) {
        self.tile_clipping_mask_ids.clear();
        self.next_stencil_id = Some(NonZeroU8::MIN);
    }

    fn remaining_stencil_ids(&self) -> usize {
        self.next_stencil_id.map_or(0, |next| usize::from(u8::MAX - next.get()) + 1)
    }

    fn take_stencil_id(&mut self) -> Option<NonZeroU8> {
        let id = self.next_stencil_id?;
        self.next_stencil_id = id.checked_add(1);
        Some(id)
    }

    /// Accounts for `group` in this pass's remaining compositing counts and
    /// worst-case `StencilClearMethod::NewPass` stencil budget.
    pub(crate) fn account_group(
        &mut self,
        group: &crate::draw::draws::Group,
        layer_composite: Option<&LayerComposite>,
        stencil_budget: &mut usize,
        new_pass_clears: bool,
    ) {
        if let Some((id, _)) = group.composited()
            && let Some(lc) = layer_composite
            && lc.composites(id)
        {
            self.remaining_composites += 1;
            if lc.draws_with_frame_depth(id) {
                self.remaining_frame_depth_composites += 1;
            }
            if lc.reads_backdrop_group(id) {
                self.remaining_backdrop_composites += 1;
            }
        }
        if new_pass_clears {
            *stencil_budget = stencil_budget.saturating_add(group.stencil_budget());
            if *stencil_budget > PaintParameters::MAX_STENCIL_VALUE {
                self.restarts_for_stencil = true;
            }
        }
    }
}

/// A pass of the backend's `Gpu` that draws draw into, and its
/// attachments' size and formats. Its depth and stencil's store ops say what
/// reads them once the pass is done; [`PaintParameters::with_pass`] upgrades
/// them only where the pass actually suspends or restarts for stencil clears.
#[derive(Clone, Copy)]
pub(crate) struct OpenPass {
    pub(crate) label: &'static str,
    pub(crate) color: Option<ColorAttachment>,
    pub(crate) depth_stencil: Option<DepthStencilAttachment>,
    pub(crate) size: Size,
    pub(crate) targets: TargetFormats,
}

impl OpenPass {
    /// The pass over the same attachments that loads them, with the
    /// stencil as `stencil` says.
    fn loading(&self, stencil: LoadOp<u32>) -> OpenPass {
        OpenPass {
            color: self.color.map(|color| ColorAttachment { load: LoadOp::Load, ..color }),
            depth_stencil: self.depth_stencil.map(|depth_stencil| DepthStencilAttachment {
                depth: LoadOp::Load,
                stencil,
                ..depth_stencil
            }),
            ..*self
        }
    }

    fn desc(&self) -> PassDesc<'static> {
        PassDesc { label: self.label, color: self.color, depth_stencil: self.depth_stencil }
    }
}

/// The state of a frame's encode: the renderer's GPU state, which the
/// encode changes, the frame's camera and values, and the active pass's state.
pub struct PaintParameters<'a> {
    pub(crate) context: &'a mut Context,

    pub(crate) transform_params: &'a TransformParameters,
    /// Whether a gesture or an animation moves the camera: draws favor speed
    /// over crispness then.
    pub(crate) camera_moving: bool,
    /// The frame's time, from the host's clock; `None` in still modes.
    pub(crate) time_point: Option<Instant>,
    /// The shapes the frame's placement tested, while a layer the frame
    /// draws reads them.
    pub(crate) collision_shapes: &'a [TestedShape],
    /// The light of the frame.
    pub(crate) light: LightPaint<'a>,

    pub(crate) pixel_ratio: f32,
    pub(crate) renderable_size: Size,
    pub(crate) pixels_to_gl_units: [f32; 2],
    /// The main frame's scissor rect (before any per-pass override).
    pub(crate) frame_scissor: Scissor,

    /// The masks of the tiles that the frame's draw groups can clip to.
    pub(crate) clip_masks: &'a mut ClipMasks,
    /// What the frame's layers drawn as a whole draw into and composite with;
    /// `None` while preparing drape draws that don't render passes.
    pub(crate) layer_composite: Option<&'a mut LayerComposite>,
    /// Whether a layer drawn as a whole can draw with the frame's depth and
    /// stencil: the frame has them, and a pass can draw into them together
    /// with the layer composite's texture.
    pub(crate) composites_with_frame_depth: bool,
    /// Whether the draws target the main map frame or a terrain drape (and if
    /// so, whether the terrain surface shades it).
    pub(crate) into: DrawsInto,
    /// Pixel size of the scaled shared target while preparing a layer routed
    /// into one whose dimensions differ from `renderable_size`.
    pub(crate) shared_target_size: Option<Size>,

    /// Whether the frame draws terrain, under which 2D layers draw without
    /// depth.
    pub(crate) terrain: bool,
    /// The ground that the layers that stand on terrain stand on, where the
    /// frame has terrain and such layers.
    pub(crate) ground: Option<Rc<FrameGround>>,
    /// The sky's fog. Disabled in drapes, which the surface fogs.
    pub(crate) fog: Fog,
    /// The frame's directional shadow map and fitted frustum when shadows are
    /// active (`None` in drapes, tile mode, or when shadows are disabled).
    pub(crate) shadow: Option<Rc<FrameShadow>>,
    pub(crate) symbol_fade_change: f32,

    /// Per-pass mutable state for the currently open GPU render pass.
    pub(crate) pass_state: PassState,
    /// Epochs of the frame-wide inputs for retaining unchanged layer draws.
    pub(crate) draw_epochs: DrawFrameEpochs,
    /// Where the frame draws the map as it lends layers the backend's
    /// commands ([`Lent::projection`](crate::draw::draws::Lent::projection)),
    /// set before the first lend.
    pub(crate) lent_transform: Option<crate::camera::FrameTransform>,
}

/// Monotonic epochs for the frame-wide inputs that layers read during
/// [`Layer::prepare`](crate::layer::Layer::prepare). A layer whose own state,
/// tiles, and relevant epochs haven't changed since it last prepared can keep
/// its previous frame's draws.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DrawFrameEpochs {
    /// Camera view, target size, pixel ratio, moving flag, terrain flag,
    /// frame depth compositing, or a failed previous submission.
    pub(crate) base: u64,
    /// Evaluated light changed.
    pub(crate) light: u64,
    /// Terrain ground elevation or depth texture changed.
    pub(crate) ground: u64,
    /// Directional shadow map frustum or texture changed.
    pub(crate) shadow: u64,
    /// Style images changed.
    pub(crate) images: u64,
}

/// How 2D layers and 3D volumes partition the `[0, 1]` depth range.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LayerDepthLayout {
    /// Upper bound of the 3D volume depth range `[0.0, range_size]`.
    pub(crate) range_size: f32,
    /// Depth spacing between consecutive 2D sub-layers.
    pub(crate) step: f32,
    /// Non-zero viewport depth span `(d - span, d)` when a flat view shows
    /// the horizon, so GPUs that clip against quantized window depth (Mali)
    /// still cut 2D layers at the far plane. Zero otherwise.
    pub(crate) span: f32,
}

impl Default for LayerDepthLayout {
    fn default() -> Self {
        Self { range_size: 1.0, step: PaintParameters::DEPTH_EPSILON, span: 0.0 }
    }
}

impl LayerDepthLayout {
    /// Maximum share of `[0, 1]` reserved for 2D layers on horizon frames,
    /// leaving at least `[0.0, 0.75]` for 3D volumes.
    const HORIZON_MAX_2D_SHARE: f32 = 0.25;
    /// Target per-sublayer spacing on horizon frames (`span = 0.75 / 512 ≈ 0.00146`).
    const HORIZON_TARGET_STEP: f32 = 1.0 / 512.0;

    /// Depth layout for `groups` draw groups. When `horizon` is true (flat
    /// Mercator with the horizon in view and no terrain), each 2D sub-layer
    /// gets a non-zero viewport depth span disjoint from its neighbors.
    #[must_use]
    pub(crate) fn for_groups(groups: usize, horizon: bool) -> Self {
        let slots = ((groups + 2) * PaintParameters::NUM_SUBLAYERS as usize) as f32;
        if !horizon {
            let step = PaintParameters::DEPTH_EPSILON;
            return Self { range_size: 1.0 - slots * step, step, span: 0.0 };
        }
        let step =
            (Self::HORIZON_MAX_2D_SHARE / slots).clamp(PaintParameters::DEPTH_EPSILON, Self::HORIZON_TARGET_STEP);
        Self { range_size: 1.0 - slots * step, step, span: 0.75 * step }
    }

    #[must_use]
    pub(crate) fn sublayer_depth(self, current_layer: u32, sub_layer: SubLayer) -> f32 {
        // Wrapping unsigned arithmetic, then a float product.
        let steps = (1u32.wrapping_add(current_layer))
            .wrapping_mul(PaintParameters::NUM_SUBLAYERS as u32)
            .wrapping_add(sub_layer.step());
        self.range_size + steps as f32 * self.step
    }
}

/// The render target's dimensions, pixel ratio, scissor, and depth-compositing capability.
#[derive(Clone, Copy)]
pub(crate) struct PaintTarget {
    pub(crate) pixel_ratio: f32,
    pub(crate) renderable_size: Size,
    pub(crate) scissor_rect: Scissor,
    pub(crate) composites_with_frame_depth: bool,
}

impl<'a> PaintParameters<'a> {
    pub(crate) const NUM_SUBLAYERS: i32 = SubLayer::COUNT as i32;
    pub(crate) const DEPTH_EPSILON: f32 = 1.0 / (1 << 16) as f32;
    pub(crate) const MAX_STENCIL_VALUE: usize = u8::MAX as usize;

    /// The parameters of the encode of `frame` into `target`, which clips with
    /// `clip_masks` and composites with `layer_composite`.
    pub(crate) fn new(
        context: &'a mut Context,
        clip_masks: &'a mut ClipMasks,
        layer_composite: &'a mut LayerComposite,
        frame: &'a Frame,
        target: PaintTarget,
    ) -> Self {
        let transform_params = &frame.transform;
        let state = &transform_params.view;
        let pixels_to_gl_units = [2.0f32 / state.size().width as f32, -2.0f32 / state.size().height as f32];

        PaintParameters {
            context,
            transform_params,
            camera_moving: frame.camera_moving,
            time_point: frame.time_point,
            collision_shapes: frame.collision_shapes.as_deref().map_or(&[], Vec::as_slice),
            light: LightPaint::new(&frame.light),
            pixel_ratio: target.pixel_ratio,
            renderable_size: target.renderable_size,
            pixels_to_gl_units,
            frame_scissor: target.scissor_rect,
            clip_masks,
            layer_composite: Some(layer_composite),
            composites_with_frame_depth: target.composites_with_frame_depth,
            into: DrawsInto::Map,
            shared_target_size: None,
            terrain: frame.terrain,
            ground: None,
            fog: fog::evaluate(frame.sky.as_ref().map(SkyPaint::new), state),
            shadow: None,
            symbol_fade_change: frame.symbol_fade_change,
            pass_state: PassState::new(Pass::Opaque, LayerDepthLayout::default(), target.scissor_rect),
            draw_epochs: DrawFrameEpochs::default(),
            lent_transform: None,
        }
    }

    /// The camera view of this encode (or drape).
    #[must_use]
    pub(crate) fn view(&self) -> &'a View {
        &self.transform_params.view
    }

    /// The parameters of the encode of a drape, which draws the frame's
    /// layers into a texture of `size` with `transform`
    /// ([`TransformParameters::for_drape`]): with the transform's view, the
    /// frame's GPU state and values, its own clip masks and stencil values,
    /// optional `layer_composite` (only needed when rendering passes), and the
    /// whole target as the scissor.
    pub(crate) fn drape<'b>(
        &'b mut self,
        transform: &'b TransformParameters,
        clip_masks: &'b mut ClipMasks,
        layer_composite: Option<&'b mut LayerComposite>,
        size: Size,
        into: DrawsInto,
    ) -> PaintParameters<'b> {
        let proj_matrix = &transform.proj_matrix;
        let pixels_to_gl_units = [
            (proj_matrix.x_axis.x / transform.pixel_scale) as f32,
            (proj_matrix.y_axis.y / transform.pixel_scale) as f32,
        ];
        let pixel_ratio = drape_pixel_ratio(pixels_to_gl_units, size);
        let scissor = Scissor::whole(size);
        PaintParameters {
            context: &mut *self.context,
            transform_params: transform,
            camera_moving: self.camera_moving,
            time_point: self.time_point,
            collision_shapes: self.collision_shapes,
            light: self.light,
            pixel_ratio,
            renderable_size: size,
            pixels_to_gl_units,
            frame_scissor: scissor,
            clip_masks,
            layer_composite,
            composites_with_frame_depth: false,
            into,
            shared_target_size: None,
            terrain: false,
            ground: None,
            fog: Fog::NONE,
            shadow: None,
            // A drape draws no symbols, and keeps no fade of theirs.
            symbol_fade_change: 1.0,
            pass_state: PassState::new(Pass::Opaque, LayerDepthLayout::default(), scissor),
            draw_epochs: self.draw_epochs,
            lent_transform: None,
        }
    }

    /// Reborrows these parameters with `layer_composite` replacing the frame's
    /// own, for a scaled shared target whose dimensions differ from the
    /// frame's.
    pub(crate) fn with_layer_composite<'b>(
        &'b mut self,
        layer_composite: &'b mut LayerComposite,
    ) -> PaintParameters<'b> {
        PaintParameters {
            context: &mut *self.context,
            transform_params: self.transform_params,
            camera_moving: self.camera_moving,
            time_point: self.time_point,
            collision_shapes: self.collision_shapes,
            light: self.light,
            pixel_ratio: self.pixel_ratio,
            renderable_size: self.renderable_size,
            pixels_to_gl_units: self.pixels_to_gl_units,
            frame_scissor: self.frame_scissor,
            clip_masks: &mut *self.clip_masks,
            layer_composite: Some(layer_composite),
            composites_with_frame_depth: self.composites_with_frame_depth,
            into: self.into,
            shared_target_size: self.shared_target_size,
            terrain: self.terrain,
            ground: self.ground.clone(),
            fog: self.fog,
            shadow: self.shadow.clone(),
            symbol_fade_change: self.symbol_fade_change,
            pass_state: PassState::new(Pass::Opaque, LayerDepthLayout::default(), self.frame_scissor),
            draw_epochs: self.draw_epochs,
            lent_transform: self.lent_transform,
        }
    }

    /// The size-independent global paint parameters of a drape, for keying
    /// drape reuse before a tile's side is settled (`world_size` and
    /// `pixel_ratio` are zeroed because both derive from the drape's side and
    /// `pixels_to_gl_units`).
    #[must_use]
    pub(crate) fn drape_paint_params(transform: &TransformParameters) -> GlobalPaintParamsUBO {
        let proj = &transform.proj_matrix;
        let pixels_to_gl_units =
            [(proj.x_axis.x / transform.pixel_scale) as f32, (proj.y_axis.y / transform.pixel_scale) as f32];
        global_paint_params_ubo(transform, Size::new(0, 0), pixels_to_gl_units, 0.0, 1.0, &Fog::NONE, None)
    }

    /// The frame as a layer reads it, to make its draws.
    #[must_use]
    pub(crate) fn frame(&self) -> LayerFrame<'a> {
        LayerFrame {
            view: self.view(),
            transform_params: self.transform_params,
            camera_moving: self.camera_moving,
            light: self.light,
            pixel_ratio: self.pixel_ratio,
            renderable_size: self.renderable_size,
            pixels_to_gl_units: self.pixels_to_gl_units,
            terrain: self.terrain,
            fog: self.fog.covers(),
            composites_with_frame_depth: self.composites_with_frame_depth,
            ground: self.ground.clone(),
            shadow: self.shadow.clone(),
            time_point: self.time_point,
            placement_fade: self.symbol_fade_change,
            collision_shapes: self.collision_shapes,
            clip_depth: self.context.caps().clip_depth(),
            into: self.into,
        }
    }

    /// What every draw of the encode reads of its frame: the target's size
    /// and the pixels' scale, the camera, the frame's values, its light and its fog.
    #[must_use]
    pub(crate) fn global_paint_params(&self) -> GlobalPaintParamsUBO {
        let ground_light = (!matches!(self.into, DrawsInto::Drape { .. }))
            .then(|| crate::render::light::GroundLight::of(self.light, self.view()));
        global_paint_params_ubo(
            self.transform_params,
            self.renderable_size,
            self.pixels_to_gl_units,
            self.pixel_ratio,
            self.symbol_fade_change,
            &self.fog,
            ground_light.as_ref(),
        )
    }

    /// The paint parameters that the frame's draws read instead of the
    /// context's global ones, which the renderer writes for the map's: a
    /// drape's own, or a scaled shared target's.
    #[must_use]
    pub(crate) fn own_paint_params(&self) -> Option<GlobalPaintParamsUBO> {
        if !matches!(self.into, DrawsInto::Map) {
            return Some(self.global_paint_params());
        }
        let size = self.shared_target_size?;
        let rel = size.height as f32 / self.renderable_size.height.max(1) as f32;
        Some(GlobalPaintParamsUBO {
            world_size: [size.width as f32, size.height as f32],
            pixel_ratio: (self.pixel_ratio * rel).max(1e-6),
            ..self.global_paint_params()
        })
    }

    /// The size and formats of the attachments that draws draw into
    /// now, `None` outside a pass.
    pub(crate) fn pass_target(&self) -> Option<(Size, TargetFormats)> {
        self.pass_state.open_pass.map(|pass| (pass.size, pass.targets))
    }

    /// The frame's scissor rect in a target of `size`: scaled with the
    /// target, for one of another size than the frame's.
    #[must_use]
    pub(crate) fn frame_scissor_in(&self, size: Size) -> Scissor {
        let base = self.frame_scissor;
        if size == self.renderable_size {
            return base;
        }
        let sx = f64::from(size.width) / f64::from(self.renderable_size.width.max(1));
        let sy = f64::from(size.height) / f64::from(self.renderable_size.height.max(1));
        Scissor {
            x: (f64::from(base.x) * sx).round() as u32,
            y: (f64::from(base.y) * sy).round() as u32,
            width: (f64::from(base.width) * sx).round() as u32,
            height: (f64::from(base.height) * sy).round() as u32,
        }
    }

    /// Where draws draw now, `None` outside a pass or where none of the
    /// pass's scissor rect is within its attachments.
    pub(crate) fn draw_target(&self) -> Option<DrawTarget> {
        let (size, targets) = self.pass_target()?;
        let scissor = self.pass_state.scissor_rect.clamp(size);
        (!scissor.is_empty()).then_some(DrawTarget { targets, scissor })
    }

    /// Runs `draw` inside a scoped GPU render pass configured by `state`,
    /// restoring the enclosing [`PassState`] when done.
    ///
    /// Depth and stencil `StoreOp`s are upgraded to `StoreOp::Store` only when
    /// `state` indicates a remaining composite or `NewPass` stencil restart
    /// will reload them.
    pub(crate) fn with_pass<R>(
        &mut self,
        gpu: &mut dyn Gpu,
        pass: OpenPass,
        state: PassState,
        draw: impl FnOnce(&mut dyn Gpu, &mut Self) -> R,
    ) -> Result<R, GpuError> {
        let prev = std::mem::replace(&mut self.pass_state, state);
        if let Err(error) = self.begin_open(gpu, pass) {
            self.pass_state = prev;
            return Err(error);
        }
        let result = draw(gpu, self);
        let ended = self.end_pass(gpu);
        self.pass_state = prev;
        ended.map(|()| result)
    }

    /// Begins `pass` on `gpu`, upgrading depth/stencil store ops according to
    /// `self.pass_state`.
    fn begin_open(&mut self, gpu: &mut dyn Gpu, pass: OpenPass) -> Result<(), GpuError> {
        gpu.begin_pass(&self.resumable(&pass))?;
        self.pass_state.open_pass = Some(pass);
        Ok(())
    }

    /// Begins `pass` on `gpu` with its exact `desc()`, without upgrading store
    /// ops (used for backdrop copy and frame present passes).
    fn begin_raw_pass(&mut self, gpu: &mut dyn Gpu, pass: OpenPass) -> Result<(), GpuError> {
        gpu.begin_pass(&pass.desc())?;
        self.pass_state.open_pass = Some(pass);
        Ok(())
    }

    /// The desc of `pass`, upgrading depth/stencil store ops only where the
    /// pass will actually suspend and reload them:
    /// - depth is stored when a remaining composited group will resume the pass
    ///   or when `StencilClearMethod::NewPass` can restart it mid-pass;
    /// - stencil is stored only when a remaining composited group draws with
    ///   the frame's own depth and stencil attachments (`own_stencil`
    ///   composites resume with `LoadOp::Clear(0)` instead of reloading
    ///   stencil from memory).
    fn resumable(&self, pass: &OpenPass) -> PassDesc<'static> {
        let mut desc = pass.desc();
        if let Some(color) = &mut desc.color {
            if self.pass_state.remaining_composites > 0 {
                color.store = StoreOp::Store;
                if self.pass_state.remaining_backdrop_composites == 0 {
                    color.resolve_target = None;
                }
            } else if self.pass_state.restarts_for_stencil {
                color.store = StoreOp::Store;
            }
        }
        if let Some(attachment) = &mut desc.depth_stencil {
            if self.pass_state.remaining_composites > 0 || self.pass_state.restarts_for_stencil {
                attachment.depth_store = StoreOp::Store;
            }
            if self.pass_state.remaining_frame_depth_composites > 0 {
                attachment.stencil_store = StoreOp::Store;
            }
        }
        desc
    }

    /// Ends the pass begun on `gpu`, the context's, if any.
    fn end_pass(&mut self, gpu: &mut dyn Gpu) -> Result<(), GpuError> {
        match self.pass_state.open_pass.take() {
            Some(_) => gpu.end_pass(),
            None => Ok(()),
        }
    }

    /// Ends the pass begun on `gpu`, the context's, and begins one over its
    /// attachments that loads them, with the stencil as `stencil` says.
    fn restart_pass(&mut self, gpu: &mut dyn Gpu, stencil: LoadOp<u32>) {
        let Some(pass) = self.pass_state.open_pass else {
            return;
        };
        let restarted = self.end_pass(gpu).and_then(|()| self.begin_open(gpu, pass.loading(stencil)));
        if let Err(error) = restarted {
            self.context.fail(format!("Restarting the {} pass failed: {error}", pass.label));
        }
    }

    /// Begins drawing the draw group `group` into the layer composite's
    /// texture, rather than into the pass begun on `gpu`, the context's,
    /// where the frame composites `group`; `None` where it doesn't, and the
    /// group draws into the pass begun. The group draws only where
    /// [`Composited::draws`] says, and
    /// [`end_composited`](Self::end_composited) then composites the texture
    /// onto the pass begun. A group that draws with the texture's own
    /// stencil starts with it cleared and resumes the frame pass with a fresh
    /// cleared stencil; one that draws with the frame's depth and stencil goes
    /// on with them.
    pub(crate) fn begin_composited(
        &mut self,
        gpu: &mut dyn Gpu,
        group: SimpleIdentity,
        group_restarts_stencil: bool,
    ) -> Option<Composited> {
        let (frame, composite, own_stencil, backdrop) = {
            let layer_composite = self.layer_composite.as_deref()?;
            let frame = self.pass_state.open_pass.filter(|_| layer_composite.composites(group))?;
            let composite = layer_composite.pass(group, &frame)?;
            let own_stencil = !layer_composite.draws_with_frame_depth(group);
            let backdrop = layer_composite.backdrop_pass(group);
            (frame, composite, own_stencil, backdrop)
        };

        self.pass_state.remaining_composites = self.pass_state.remaining_composites.saturating_sub(1);
        if !own_stencil {
            self.pass_state.remaining_frame_depth_composites =
                self.pass_state.remaining_frame_depth_composites.saturating_sub(1);
        }
        if backdrop.is_some() {
            self.pass_state.remaining_backdrop_composites =
                self.pass_state.remaining_backdrop_composites.saturating_sub(1);
        }
        let outer_composites = self.pass_state.remaining_composites;
        let outer_frame_depth_composites = self.pass_state.remaining_frame_depth_composites;
        let outer_backdrop_composites = self.pass_state.remaining_backdrop_composites;
        let outer_restarts_stencil = self.pass_state.restarts_for_stencil;

        let mut drawn = self.end_pass(gpu);
        if drawn.is_ok()
            && let Some(backdrop) = backdrop
        {
            drawn = self.begin_raw_pass(gpu, backdrop);
            if drawn.is_ok() {
                if let Some(target) = self.draw_target()
                    && let Err(error) = self.copy_frame(gpu, target)
                {
                    self.context.fail(format!("Copying the frame failed: {error}"));
                }
                drawn = self.end_pass(gpu);
            }
        }
        // The group's draws don't nest another composite inside this pass;
        // preserve color/depth if this group (or a frame-depth group inheriting
        // the outer stencil allocator) can overflow stencil on `NewPass`.
        self.pass_state.remaining_composites = 0;
        self.pass_state.remaining_frame_depth_composites = 0;
        self.pass_state.remaining_backdrop_composites = 0;
        self.pass_state.restarts_for_stencil = (group_restarts_stencil || (!own_stencil && outer_restarts_stencil))
            && self.context.caps().stencil_clear() == StencilClearMethod::NewPass;
        drawn = drawn.and_then(|()| self.begin_open(gpu, composite));
        let began = drawn.is_ok();
        if let Err(error) = drawn {
            self.context.fail(format!("Beginning the layer composite's pass failed: {error}"));
        }
        if began && own_stencil {
            self.pass_state.reset_stencil();
        }
        Some(Composited {
            group,
            frame,
            began,
            own_stencil,
            outer_composites,
            outer_frame_depth_composites,
            outer_backdrop_composites,
            outer_restarts_stencil,
            unended: Unended,
        })
    }

    /// Copies the layer composite's frame texture onto `target`, of the open
    /// pass.
    fn copy_frame(&mut self, gpu: &mut dyn Gpu, target: DrawTarget) -> Result<(), GpuError> {
        let Some(layer_composite) = self.layer_composite.as_deref_mut() else {
            return Ok(());
        };
        layer_composite.copy_frame(gpu, target, self.context)
    }

    /// Ends the draws `begin_composited` began, and composites what they drew
    /// onto the frame's pass, which this begins again.
    pub(crate) fn end_composited(&mut self, gpu: &mut dyn Gpu, composited: Composited) {
        let Composited {
            group,
            frame,
            began,
            own_stencil,
            outer_composites,
            outer_frame_depth_composites,
            outer_backdrop_composites,
            outer_restarts_stencil,
            unended,
        } = composited;
        std::mem::forget(unended);
        if began && let Err(error) = self.end_pass(gpu) {
            self.context.fail(format!("Ending the layer composite's pass failed: {error}"));
        }
        self.pass_state.remaining_composites = outer_composites;
        self.pass_state.remaining_frame_depth_composites = outer_frame_depth_composites;
        self.pass_state.remaining_backdrop_composites = outer_backdrop_composites;
        self.pass_state.restarts_for_stencil = outer_restarts_stencil;
        if own_stencil {
            self.pass_state.reset_stencil();
        }
        let stencil_load = if own_stencil { LoadOp::Clear(0) } else { LoadOp::Load };
        if let Err(error) = self.begin_open(gpu, frame.loading(stencil_load)) {
            self.context.fail(format!("Resuming the {} pass failed: {error}", frame.label));
        } else if began && let Some(target) = self.draw_target() {
            // What drew with the frame's depth tested it as it drew, and
            // left its own there, in front of the layer's. The others
            // composite at the depth of the current layer: layers above
            // that drew into the depth buffer hide them.
            let depth = if own_stencil {
                self.depth_mode_for_sublayer(SubLayer::L0, DepthMaskType::ReadOnly)
            } else {
                DepthMode::disabled()
            };
            if let Some(layer_composite) = self.layer_composite.as_deref_mut() {
                layer_composite.draw(gpu, target, depth, self.context, group);
            }
        }
    }

    /// Ends the frame's pass, which drew into the layer composite's frame
    /// texture, and begins `present`, which the whole texture is copied
    /// into: outside the frame's scissor rect, it holds what the frame's
    /// pass cleared it to. Does nothing where the frame drew into its target.
    pub(crate) fn present_frame(&mut self, gpu: &mut dyn Gpu, present: OpenPass) -> Result<(), GpuError> {
        if self.layer_composite.as_deref().and_then(LayerComposite::frame_texture).is_none() {
            return Ok(());
        }
        self.end_pass(gpu)?;
        self.begin_raw_pass(gpu, present)?;
        let OpenPass { size, targets, .. } = present;
        self.copy_frame(gpu, DrawTarget { targets, scissor: Scissor::whole(size) })
    }

    /// Whether the current layer draws in the opaque pass: front to back,
    /// with depth, which the open pass must have; into a color target alone,
    /// layers draw in their order. On the globe, 2D layers are ordered by
    /// draw order alone; their Z is the back-hemisphere clip. Over terrain
    /// they draw flat, on top of it.
    #[must_use]
    pub(crate) fn opaque_pass_enabled_for_layer(&self) -> bool {
        self.pass_state.current_layer >= self.pass_state.opaque_pass_cutoff
            && self.pass_state.open_pass.is_some_and(|pass| pass.targets.depth_stencil.is_some())
            && !self.view().is_globe()
            && !self.terrain
    }

    /// Whether the current 2D layer tests and writes the sublayer depth buffer.
    /// Layers above a `Depth::Off` layer (with no 3D volume below) are kept out
    /// of the opaque pass so they draw after it, while still keeping sublayer
    /// depth testing in the translucent pass.
    #[must_use]
    pub(crate) fn depth_test_enabled_for_layer(&self) -> bool {
        self.pass_state.current_layer >= self.pass_state.depth_test_cutoff && !self.view().is_globe() && !self.terrain
    }

    /// Whether flat 2D layers need a non-zero per-sublayer depth span to clip
    /// cleanly at the horizon.
    #[must_use]
    pub(crate) fn needs_horizon_depth_span(&self) -> bool {
        self.view().shows_horizon() && !self.view().is_globe() && !self.terrain
    }

    #[must_use]
    pub(crate) fn sublayer_depth(depth_range_size: f32, current_layer: u32, sub_layer: SubLayer) -> f32 {
        LayerDepthLayout { range_size: depth_range_size, step: Self::DEPTH_EPSILON, span: 0.0 }
            .sublayer_depth(current_layer, sub_layer)
    }

    #[must_use]
    pub(crate) fn depth_mode_for_sublayer(&self, sub_layer: SubLayer, mask: DepthMaskType) -> DepthMode {
        if !self.depth_test_enabled_for_layer() {
            return DepthMode::disabled();
        }

        let depth =
            self.pass_state.depth_layout.sublayer_depth(self.pass_state.current_layer, sub_layer).clamp(0.0, 1.0);
        let lo = (depth - self.pass_state.depth_layout.span).max(0.0);
        DepthMode { func: CompareFunction::LessEqual, mask, range: (lo, depth) }
    }

    /// Depth state for a 2D sub-layer draw whose vertex shader writes its
    /// layer depth in clip-space Z (`applyLayerDepth`), keeping a fixed
    /// `[0, 1]` viewport depth range.
    #[must_use]
    pub(crate) fn depth_mode_for_clip_sublayer(&self, mask: DepthMaskType) -> DepthMode {
        if !self.depth_test_enabled_for_layer() {
            return DepthMode::disabled();
        }

        DepthMode { func: CompareFunction::LessEqual, mask, range: (0.0, 1.0) }
    }

    /// The depth of `depth_mode_for_sublayer(0, ..)` where 2D layers write
    /// depth, whether or not the current layer does.
    #[must_use]
    pub(crate) fn layer_depth(&self) -> f32 {
        self.pass_state.depth_layout.sublayer_depth(self.pass_state.current_layer, SubLayer::L0)
    }

    #[must_use]
    pub(crate) fn depth_mode_for_3d(&self, mask: DepthMaskType) -> DepthMode {
        DepthMode { func: CompareFunction::LessEqual, mask, range: (0.0, self.pass_state.depth_layout.range_size) }
    }

    pub(crate) fn clear_stencil(&mut self, gpu: &mut dyn Gpu) {
        self.pass_state.reset_stencil();

        match self.context.caps().stencil_clear() {
            StencilClearMethod::NewPass => self.restart_pass(gpu, LoadOp::Clear(0)),
            StencilClearMethod::Command => {
                if self.pass_state.open_pass.is_some()
                    && let Err(error) = gpu.clear_stencil(0)
                {
                    self.context.fail(format!("Clearing the stencil failed: {error}"));
                }
            }
            StencilClearMethod::Draw => {
                if let Some(target) = self.draw_target() {
                    self.clip_masks.clear(gpu, target, self.context);
                }
            }
        }
        self.context.rendering_stats().stencil_clears += 1;
    }

    fn draw_clip_masks(&mut self, gpu: &mut dyn Gpu, masks: &[(UnwrappedTileID, u8)]) {
        if let Some(target) = self.draw_target() {
            self.clip_masks.draw(gpu, masks, target, self.context);
        }
    }

    /// Renders the clipping masks of `tile_ids`, unless the stencil buffer
    /// already holds exactly theirs.
    pub(crate) fn render_tile_clipping_masks(&mut self, gpu: &mut dyn Gpu, tile_ids: &[UnwrappedTileID]) {
        let covered = self.pass_state.tile_clipping_mask_ids.len() == tile_ids.len()
            && self.pass_state.tile_clipping_mask_ids.keys().zip(tile_ids.iter()).all(|(a, b)| a == b);
        if covered || self.pass_target().is_none() {
            return;
        }

        self.pass_state.tile_clipping_mask_ids.clear();

        // If the stencil doesn't have enough unused values left, clear it so
        // none of the new values remain set somewhere in it. Otherwise the
        // masks overwrite it incrementally.
        if tile_ids.len() > self.pass_state.remaining_stencil_ids() {
            self.clear_stencil(gpu);
        }

        let mut masks = Vec::with_capacity(tile_ids.len());
        for tile_id in tile_ids {
            if self.pass_state.tile_clipping_mask_ids.contains_key(tile_id) {
                continue;
            }
            let Some(id) = self.pass_state.take_stencil_id() else {
                debug_assert!(false, "tile set exceeded {} stencil values", Self::MAX_STENCIL_VALUE);
                break;
            };
            self.pass_state.tile_clipping_mask_ids.insert(*tile_id, id);
            masks.push((*tile_id, id.get()));
        }

        if !masks.is_empty() {
            self.draw_clip_masks(gpu, &masks);
            self.context.rendering_stats().stencil_updates += 1;
        }
    }

    /// Clears the stencil and renders the masks of `tile_ids`, which may be
    /// more than the stencil has values, as
    /// [`render_tile_clipping_masks`](Self::render_tile_clipping_masks)
    /// renders them, except that only the tiles of `run`, at most
    /// [`MAX_STENCIL_VALUE`](Self::MAX_STENCIL_VALUE) of them, get values of
    /// their own. The others write 0, which no tile's mask holds, so a draw
    /// that clips to a tile of `run` still draws nowhere another tile's mask
    /// covers.
    pub(crate) fn render_tile_clipping_mask_run(
        &mut self,
        gpu: &mut dyn Gpu,
        tile_ids: &[UnwrappedTileID],
        run: &VecSet<UnwrappedTileID>,
    ) {
        if self.pass_target().is_none() {
            return;
        }
        self.clear_stencil(gpu);
        let mut masks = Vec::with_capacity(tile_ids.len());
        for tile_id in tile_ids {
            if self.pass_state.tile_clipping_mask_ids.contains_key(tile_id) {
                continue;
            }
            if !run.contains(tile_id) {
                masks.push((*tile_id, 0));
            } else if let Some(id) = self.pass_state.take_stencil_id() {
                self.pass_state.tile_clipping_mask_ids.insert(*tile_id, id);
                masks.push((*tile_id, id.get()));
            }
        }
        if !masks.is_empty() {
            self.draw_clip_masks(gpu, &masks);
            self.context.rendering_stats().stencil_updates += 1;
        }
    }

    #[must_use]
    pub(crate) fn stencil_mode_for_clipping(&self, tile_id: &UnwrappedTileID) -> StencilMode {
        let it = self.pass_state.tile_clipping_mask_ids.get(tile_id);
        debug_assert!(it.is_some());
        Self::clipping_stencil(it.copied().map_or(0, NonZeroU8::get))
    }

    /// The stencil of a draw that clips to the tile mask `id`.
    #[must_use]
    pub(crate) fn clipping_stencil(id: u8) -> StencilMode {
        StencilMode {
            test: Test::Equal { mask: 0b1111_1111 },
            ref_: id,
            mask: 0b0000_0000,
            fail: StencilOpType::Keep,
            depth_fail: StencilOpType::Keep,
            pass: StencilOpType::Replace,
        }
    }

    /// The stencil of a 3D draw that clips to where none of the 3D draws
    /// of the stencil value `id` drew before it.
    #[must_use]
    pub(crate) fn volume_stencil(id: u8) -> StencilMode {
        StencilMode {
            test: Test::NotEqual { mask: 0b1111_1111 },
            ref_: id,
            mask: 0b1111_1111,
            fail: StencilOpType::Keep,
            depth_fail: StencilOpType::Keep,
            pass: StencilOpType::Replace,
        }
    }

    pub(crate) fn stencil_mode_for_3d(&mut self, gpu: &mut dyn Gpu) -> StencilMode {
        let id = if let Some(id) = self.pass_state.take_stencil_id() {
            id
        } else {
            self.clear_stencil(gpu);
            // `clear_stencil` resets `next_stencil_id` to `Some(NonZeroU8::MIN)`.
            self.pass_state.take_stencil_id().unwrap_or(NonZeroU8::MIN)
        };

        // We're potentially destroying the stencil clipping mask in this
        // pass. That means we'll have to recreate it for the next source if
        // any.
        self.pass_state.tile_clipping_mask_ids.clear();

        Self::volume_stencil(id.get())
    }
}

/// Texels of a drape of `size` per logical pixel of the view.
///
/// A drape projects its tile square onto `[-1, 1]` NDC, so `size.width / 2`
/// texels span 1 NDC unit while `pixels_to_gl_units[0]` NDC units span 1
/// logical pixel.
pub(crate) fn drape_pixel_ratio(pixels_to_gl_units: [f32; 2], size: Size) -> f32 {
    (size.width as f32 * 0.5 * pixels_to_gl_units[0].abs()).max(1e-6)
}

fn global_paint_params_ubo(
    transform: &TransformParameters,
    size: Size,
    pixels_to_gl_units: [f32; 2],
    pixel_ratio: f32,
    symbol_fade_change: f32,
    fog: &Fog,
    ground_light: Option<&crate::render::light::GroundLight>,
) -> GlobalPaintParamsUBO {
    let view = &transform.view;
    let (light_ambient, light_direct, light_globe_dir) = match ground_light {
        Some(light) => (
            [light.ambient[0], light.ambient[1], light.ambient[2], light.flat_ndotl],
            [light.direct[0], light.direct[1], light.direct[2], 0.0],
            [light.globe_dir[0], light.globe_dir[1], light.globe_dir[2], view.projection_transition() as f32],
        ),
        None => ([0.0; 4], [0.0; 4], [0.0; 4]),
    };
    GlobalPaintParamsUBO {
        units_to_pixels: [1.0 / pixels_to_gl_units[0], 1.0 / pixels_to_gl_units[1]],
        world_size: [size.width as f32, size.height as f32],
        camera_to_center_distance: view.camera_to_center_distance() as f32,
        symbol_fade_change,
        aspect_ratio: view.size().aspect_ratio(),
        pixel_ratio,
        map_zoom: view.zoom() as f32,
        shows_horizon: i32::from(view.shows_horizon()),
        far_z: transform.max_clip_w,
        pad3: 0.0,
        fog_color: fog.fog_color,
        fog_horizon_color: fog.horizon_color,
        fog_depth_range: fog.depth_range,
        fog_sky_color: fog.sky_color,
        fog_sky_gradient: fog.sky_gradient,
        fog_ground_blend: fog.ground_blend,
        fog_horizon_blend: fog.horizon_blend,
        light_ambient,
        light_direct,
        light_globe_dir,
    }
}

#[cfg(test)]
mod tests {
    use mln_gfx::color_mode::Rgba;
    use mln_gfx::gpu::{Caps, TextureDesc, TextureFormat, TextureUsage};
    use mln_style::types::LayerBlendType;

    use super::*;
    use crate::camera::ConstrainMode;
    use crate::camera::transform::Transform;
    use crate::draw::fake_gpu::FakeGpu;
    use crate::render::layer_composite::Composite;

    const TEST_SIZE: Size = Size::new(64, 64);
    const DEPTH_STENCIL: TextureFormat = TextureFormat::Depth24PlusStencil8;
    const TARGETS: TargetFormats = TargetFormats::single(Some(TextureFormat::Rgba8Unorm), Some(DEPTH_STENCIL));

    fn test_frame() -> Frame {
        let mut transform = Transform::new(ConstrainMode::HeightOnly);
        transform.resize(mln_style::size::Size::new(TEST_SIZE.width, TEST_SIZE.height)).unwrap();
        Frame::of_view(transform.view())
    }

    fn test_open_pass(gpu: &mut FakeGpu) -> OpenPass {
        let desc = |format| TextureDesc {
            label: "test",
            size: TEST_SIZE,
            format,
            usage: TextureUsage { render_target: true, ..TextureUsage::default() },
            mipmapped: false,
            sample_count: 1,
        };
        let color = gpu.create_texture(&desc(TextureFormat::Rgba8Unorm)).unwrap();
        let depth_stencil = gpu.create_texture(&desc(DEPTH_STENCIL)).unwrap();
        OpenPass {
            label: "main",
            color: Some(ColorAttachment::stored(color, LoadOp::Clear(Rgba::new(0.0, 0.0, 0.0, 1.0)))),
            depth_stencil: Some(DepthStencilAttachment::cleared(depth_stencil, StoreOp::Discard)),
            size: TEST_SIZE,
            targets: TARGETS,
        }
    }

    fn test_target() -> PaintTarget {
        PaintTarget {
            pixel_ratio: 1.0,
            renderable_size: TEST_SIZE,
            scissor_rect: Scissor::whole(TEST_SIZE),
            composites_with_frame_depth: false,
        }
    }

    fn run_pass(
        stencil_clear: StencilClearMethod,
        composite: Option<(SimpleIdentity, Composite)>,
        configure: impl FnOnce(&mut PassState),
        body: impl FnOnce(&mut dyn Gpu, &mut PaintParameters<'_>),
    ) -> Vec<DepthStencilAttachment> {
        let mut gpu = FakeGpu::default();
        gpu.set_caps(Caps { stencil_clear, ..*gpu.caps() });
        let mut context = Context::new(*gpu.caps());
        let (mut clip_masks, mut layer_composite) = (ClipMasks::default(), LayerComposite::default());
        if let Some(entry) = composite {
            layer_composite.update(
                &mut gpu,
                &mut context,
                crate::render::layer_composite::CompositeFrame {
                    size: TEST_SIZE,
                    formats: None,
                    copy_for_alpha: false,
                    sample_count: 1,
                    transient_msaa: true,
                    allow_frame_depth: true,
                },
                &[entry],
            );
        }
        let frame = test_frame();
        let pass = test_open_pass(&mut gpu);
        let mut state = PassState::new(Pass::Translucent, LayerDepthLayout::default(), Scissor::whole(TEST_SIZE));
        configure(&mut state);
        let mut params =
            PaintParameters::new(&mut context, &mut clip_masks, &mut layer_composite, &frame, test_target());
        params.with_pass(&mut gpu, pass, state, body).unwrap();
        assert_eq!(context.device().take_failure(), None);
        let ds = gpu.passes().iter().map(|(_, ds)| ds.unwrap()).collect();
        drop((clip_masks, layer_composite));
        context.tear_down(&mut gpu);
        ds
    }

    #[test]
    fn new_pass_without_stencil_overflow_discards_depth_and_stencil() {
        let passes = run_pass(StencilClearMethod::NewPass, None, |_| {}, |_, _| {});
        assert_eq!(passes.len(), 1);
        assert_eq!((passes[0].depth_store, passes[0].stencil_store), (StoreOp::Discard, StoreOp::Discard));
    }

    #[test]
    fn new_pass_with_stencil_overflow_stores_depth_and_restarts_cleanly() {
        let passes = run_pass(
            StencilClearMethod::NewPass,
            None,
            |s| s.restarts_for_stencil = true,
            |gpu, params| params.clear_stencil(gpu),
        );
        assert_eq!(passes.len(), 2);
        assert_eq!((passes[0].depth_store, passes[0].stencil_store), (StoreOp::Store, StoreOp::Discard));
        assert_eq!((passes[1].depth, passes[1].stencil), (LoadOp::Load, LoadOp::Clear(0)));
    }

    #[test]
    fn own_stencil_composite_discards_stencil_and_final_pass_discards_depth() {
        let group = SimpleIdentity::new();
        let composite = Composite { opacity: 0.5, blend: LayerBlendType::Normal, frame_depth: false };
        let passes = run_pass(
            StencilClearMethod::Draw,
            Some((group, composite)),
            |s| s.remaining_composites = 1,
            |gpu, params| {
                let c = params.begin_composited(gpu, group, false).expect("composited");
                params.end_composited(gpu, c);
            },
        );
        assert_eq!(passes.len(), 3);
        assert_eq!((passes[0].depth_store, passes[0].stencil_store), (StoreOp::Store, StoreOp::Discard));
        assert_eq!((passes[1].depth_store, passes[1].stencil_store), (StoreOp::Discard, StoreOp::Discard));
        assert_eq!((passes[2].depth, passes[2].stencil), (LoadOp::Load, LoadOp::Clear(0)));
        assert_eq!((passes[2].depth_store, passes[2].stencil_store), (StoreOp::Discard, StoreOp::Discard));
    }

    #[test]
    fn frame_depth_composite_stores_stencil_until_final_pass() {
        let group = SimpleIdentity::new();
        let composite = Composite { opacity: 0.5, blend: LayerBlendType::Normal, frame_depth: true };
        let passes = run_pass(
            StencilClearMethod::Draw,
            Some((group, composite)),
            |s| {
                s.remaining_composites = 1;
                s.remaining_frame_depth_composites = 1;
            },
            |gpu, params| {
                let c = params.begin_composited(gpu, group, false).expect("composited");
                params.end_composited(gpu, c);
            },
        );
        assert_eq!(passes.len(), 3);
        assert_eq!((passes[0].depth_store, passes[0].stencil_store), (StoreOp::Store, StoreOp::Store));
        assert_eq!((passes[1].depth, passes[1].stencil), (LoadOp::Load, LoadOp::Load));
        assert_eq!((passes[1].depth_store, passes[1].stencil_store), (StoreOp::Store, StoreOp::Store));
        assert_eq!((passes[2].depth, passes[2].stencil), (LoadOp::Load, LoadOp::Load));
        assert_eq!((passes[2].depth_store, passes[2].stencil_store), (StoreOp::Discard, StoreOp::Discard));
    }

    #[test]
    fn with_pass_restores_enclosing_pass_state() {
        let mut gpu = FakeGpu::default();
        let mut context = Context::new(*gpu.caps());
        let (mut clip_masks, mut layer_composite) = (ClipMasks::default(), LayerComposite::default());
        let frame = test_frame();
        let pass = test_open_pass(&mut gpu);
        let mut params =
            PaintParameters::new(&mut context, &mut clip_masks, &mut layer_composite, &frame, test_target());
        params.pass_state.current_layer = 7;
        params.pass_state.depth_test_cutoff = 3;
        let inner_scissor = Scissor { x: 4, y: 4, width: 16, height: 16 };
        let state = PassState::new(Pass::Opaque, LayerDepthLayout::default(), inner_scissor);
        params
            .with_pass(&mut gpu, pass, state, |_, params| {
                assert_eq!((params.pass_state.current_layer, params.pass_state.depth_test_cutoff), (0, 0));
                assert_eq!(params.pass_state.scissor_rect, inner_scissor);
                params.pass_state.current_layer = 42;
            })
            .unwrap();
        assert_eq!((params.pass_state.current_layer, params.pass_state.depth_test_cutoff), (7, 3));
        assert_eq!(params.pass_state.scissor_rect, Scissor::whole(TEST_SIZE));
        drop((clip_masks, layer_composite));
        context.tear_down(&mut gpu);
    }

    #[test]
    fn tile_clipping_masks_fit_all_255_values_before_clearing() {
        let tiles: Vec<_> = (0i64..256).map(|x| UnwrappedTileID::new(8, x, 0)).collect();
        let passes = run_pass(
            StencilClearMethod::NewPass,
            None,
            |s| s.restarts_for_stencil = true,
            |gpu, params| {
                params.render_tile_clipping_masks(gpu, &tiles[..255]);
                assert_eq!(params.context.rendering_stats().stencil_clears, 0);
                assert_eq!(params.stencil_mode_for_clipping(&tiles[0]).ref_, 1);
                assert_eq!(params.stencil_mode_for_clipping(&tiles[254]).ref_, 255);

                // The 256th tile exhausts the stencil and triggers a clear, restarting at 1.
                params.render_tile_clipping_masks(gpu, &tiles[255..]);
                assert_eq!(params.context.rendering_stats().stencil_clears, 1);
                assert_eq!(params.stencil_mode_for_clipping(&tiles[255]).ref_, 1);
            },
        );
        assert_eq!(passes.len(), 2);
    }

    #[test]
    fn volume_stencil_uses_all_255_values_before_clearing() {
        let passes = run_pass(
            StencilClearMethod::NewPass,
            None,
            |s| s.restarts_for_stencil = true,
            |gpu, params| {
                for expected in 1u8..=u8::MAX {
                    assert_eq!(params.stencil_mode_for_3d(gpu).ref_, expected);
                }
                assert_eq!(params.context.rendering_stats().stencil_clears, 0);

                assert_eq!(params.stencil_mode_for_3d(gpu).ref_, 1);
                assert_eq!(params.context.rendering_stats().stencil_clears, 1);
            },
        );
        assert_eq!(passes.len(), 2);
    }

    #[test]
    fn drape_pixel_ratio_tracks_drape_texels_per_logical_pixel() {
        use approx::assert_relative_eq;

        let mut gpu = FakeGpu::default();
        let mut context = Context::new(*gpu.caps());
        let (mut clip_masks, mut layer_composite) = (ClipMasks::default(), LayerComposite::default());
        let frame = test_frame();
        let target = PaintTarget { pixel_ratio: 3.0, ..test_target() };
        let mut params = PaintParameters::new(&mut context, &mut clip_masks, &mut layer_composite, &frame, target);

        let tile = UnwrappedTileID::new(3, 0, 0);
        let mut drape_masks = ClipMasks::default();

        let mut check = |params: &mut PaintParameters<'_>, zoom: f64, pixel_scale: f64, side: u32, expected: f32| {
            let mut transform = Transform::new(ConstrainMode::HeightOnly);
            transform.resize(mln_style::size::Size::new(512, 512)).unwrap();
            transform.jump_to(&crate::camera::CameraOptions { zoom: Some(zoom), ..Default::default() });
            let drape_transform = TransformParameters::for_drape(transform.view(), pixel_scale, &tile);
            let drape = params.drape(
                &drape_transform,
                &mut drape_masks,
                None,
                Size::new(side, side),
                DrawsInto::Drape { lit: false },
            );
            assert_relative_eq!(drape.frame().pixel_ratio(), expected, epsilon = 1e-5);
            assert_relative_eq!(drape.global_paint_params().pixel_ratio, expected, epsilon = 1e-5);
        };

        // At z=3.0 a z3 tile is 512 CSS px wide: a 1024 px drape is 2.0 texels/CSS px regardless of 3x screen DPR.
        check(&mut params, 3.0, 1.0, 1024, 2.0);
        // Half a zoom deeper the tile spans 512 * sqrt(2) CSS px, so the same drape is sqrt(2) texels/CSS px.
        check(&mut params, 3.5, 1.0, 1024, std::f32::consts::SQRT_2);
        // Shrinking the drape halves its texel density.
        check(&mut params, 3.0, 1.0, 512, 1.0);
        // Non-unit pixel scale (globe) scales logical pixels inversely.
        check(&mut params, 3.0, 0.5, 1024, 4.0);

        drop((drape_masks, clip_masks, layer_composite));
        context.tear_down(&mut gpu);
    }
}
