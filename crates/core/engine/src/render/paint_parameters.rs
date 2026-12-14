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
use mln_style::time::Instant;

use crate::camera::{ProjectionData, View};
use crate::draw::context::Context;
use crate::draw::draws::{DrawsInto, LayerFrame, SubLayer};
use crate::draw::identity::SimpleIdentity;
use crate::draw::projection::TileProjections;
use crate::placement::TestedShape;
use crate::render::clip_masks::ClipMasks;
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
    /// The frame's tile masks and next stencil value, where the group's
    /// draws don't share them: they draw with the texture's own stencil.
    frame_stencil: Option<(VecMap<UnwrappedTileID, i32>, i32)>,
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
    /// The near plane of `near_clipped_proj_matrix`, in pixels.
    pub(crate) near_clipped_near_z: f64,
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

        // A second projection matrix for the layers that test depth as
        // space (fill-extrusion), with the near plane farther out for depth
        // precision: a fiftieth of the view's height. Any farther, and a steep
        // view clips the roofs nearest it.
        let near_clipped_near_z = f64::from(state.size().height) / 50.0;
        let near_clipped_proj_matrix = state.projection_matrix_with(near_clipped_near_z, false);

        TransformParameters {
            proj_matrix,
            aligned_proj_matrix,
            near_clipped_proj_matrix,
            near_clipped_near_z,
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
            near_clipped_near_z: 0.0,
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

/// Where a draw draws in the open pass: the pass's attachments' size and
/// formats, and the scissor rect within them, `None` where nothing of the
/// frame's scissor rect is.
#[derive(Clone, Copy)]
pub(crate) struct DrawTarget {
    pub(crate) size: Size,
    pub(crate) targets: TargetFormats,
    pub(crate) scissor: Option<Scissor>,
}

/// The frame's tile masks in its stencil and its next stencil value, while
/// a pass of a stencil of its own draws.
pub(crate) struct FrameStencil(VecMap<UnwrappedTileID, i32>, i32);

/// A pass of the backend's `Gpu` that draws draw into, and its
/// attachments' size and formats. Its depth and stencil's store ops say what
/// reads them once the pass is done; [`PaintParameters::begin_pass`] stores
/// them too where the encode ends the pass and resumes it.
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
/// encode changes, the frame's camera and values, and where its passes are.
pub struct PaintParameters<'a> {
    pub(crate) context: &'a mut Context,
    /// The pass of the backend's `Gpu` that draws draw into, while one
    /// is open.
    open_pass: Option<OpenPass>,
    /// Whether a composited draw group can end the open pass and resume it
    /// ([`begin_composited`](Self::begin_composited)).
    open_pass_suspends: bool,

    pub(crate) transform_params: &'a TransformParameters,
    pub(crate) view: &'a View,
    /// Whether a gesture or an animation moves the camera: draws favor speed
    /// over crispness then.
    pub(crate) camera_moving: bool,
    /// The frame's time, from the host's clock; `None` in still modes.
    pub(crate) time_point: Option<Instant>,
    /// The shapes the frame's placement tested, while a layer the frame
    /// draws reads them.
    pub(crate) collision_shapes: &'a [TestedShape],
    /// The light of the frame.
    pub(crate) light: &'a crate::render::light::EvaluatedLight,

    pub(crate) pass: Pass,

    pub(crate) pixel_ratio: f32,
    pub(crate) renderable_size: Size,
    pub(crate) pixels_to_gl_units: [f32; 2],

    /// The masks of the tiles that the frame's draw groups can clip to.
    pub(crate) clip_masks: &'a mut ClipMasks,
    /// What the frame's layers drawn as a whole draw into and composite with.
    pub(crate) layer_composite: &'a mut LayerComposite,
    /// Whether a layer drawn as a whole can draw with the frame's depth and
    /// stencil: the frame has them, and a pass can draw into them together
    /// with the layer composite's texture.
    pub(crate) composites_with_frame_depth: bool,
    /// The stencil value of each tile whose mask the stencil buffer holds.
    tile_clipping_mask_ids: VecMap<UnwrappedTileID, i32>,
    next_stencil_id: i32,
    /// The tile of the drape that the draws go into, whose mask covers the
    /// whole target; `None` for the frame.
    drape_tile: Option<UnwrappedTileID>,
    /// Pixel size of the scaled shared target while preparing a layer routed
    /// into one whose dimensions differ from `renderable_size`.
    pub(crate) shared_target_size: Option<Size>,
    /// Whether the draws go into a drape whose shading the terrain's surface
    /// adds ([`SurfaceLight`](crate::render::terrain::SurfaceLight)): a hillshade
    /// draws its slopes there, unlit.
    pub(crate) drape_lit: bool,

    pub(crate) current_layer: u32,
    pub(crate) depth_layout: LayerDepthLayout,
    /// Whether the frame draws terrain, under which 2D layers draw without
    /// depth.
    pub(crate) terrain: bool,
    /// The ground that the layers that stand on terrain stand on, where the
    /// frame has terrain and such layers.
    pub(crate) ground: Option<Rc<FrameGround>>,
    /// The frame's directional shadow map and fitted frustum when shadows are
    /// active (`None` in drapes, tile mode, or when shadows are disabled).
    pub(crate) shadow: Option<Rc<FrameShadow>>,
    /// The number of draw groups above the lowest active 3D volume layer,
    /// which draw without sublayer depth testing
    /// ([`RenderOrchestrator::pass_cutoffs`](crate::render::orchestrator::RenderOrchestrator::pass_cutoffs)).
    pub(crate) depth_test_cutoff: u32,
    /// The number of draw groups above the lowest active layer that draws 3D
    /// volume geometry or bypasses depth testing (`Depth::Off`), which draw in
    /// the translucent pass rather than ahead of it in the opaque pass
    /// ([`RenderOrchestrator::pass_cutoffs`](crate::render::orchestrator::RenderOrchestrator::pass_cutoffs)).
    pub(crate) opaque_pass_cutoff: u32,
    pub(crate) symbol_fade_change: f32,

    pub(crate) scissor_rect: Scissor,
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
    pub(crate) const MAX_STENCIL_VALUE: i32 = 255;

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
            open_pass: None,
            open_pass_suspends: false,
            transform_params,
            view: state,
            camera_moving: frame.camera_moving,
            time_point: frame.time_point,
            collision_shapes: frame.collision_shapes.as_deref().map_or(&[], Vec::as_slice),
            light: &frame.light,
            pass: Pass::Opaque,
            pixel_ratio: target.pixel_ratio,
            renderable_size: target.renderable_size,
            pixels_to_gl_units,
            clip_masks,
            layer_composite,
            composites_with_frame_depth: target.composites_with_frame_depth,
            tile_clipping_mask_ids: VecMap::new(),
            next_stencil_id: 1,
            drape_tile: None,
            shared_target_size: None,
            drape_lit: false,
            // The renderer sets these before use.
            current_layer: 0,
            depth_layout: LayerDepthLayout::default(),
            terrain: frame.terrain,
            ground: None,
            shadow: None,
            depth_test_cutoff: 0,
            opaque_pass_cutoff: 0,
            symbol_fade_change: frame.symbol_fade_change,
            scissor_rect: target.scissor_rect,
            draw_epochs: DrawFrameEpochs::default(),
            lent_transform: None,
        }
    }

    /// The parameters of the encode of a drape, which draws the frame's
    /// layers into a texture of `size` over its tile `tile` with `transform`
    /// ([`TransformParameters::for_drape`]): with the transform's view, the
    /// frame's GPU state and values, but its own clip masks and stencil
    /// values, its layers drawn as a whole into and composited by
    /// `layer_composite`, of `size`, with their own depth, and the whole
    /// target as the scissor. The layers draw with depth, front to back in
    /// the opaque pass. A map pixel is a pixel of the projection over the
    /// transform's pixel scale, so
    /// [`pixels_to_gl_units`](Self::pixels_to_gl_units) are the projection's
    /// scale over the pixel scale.
    pub(crate) fn drape<'b>(
        &'b mut self,
        transform: &'b TransformParameters,
        clip_masks: &'b mut ClipMasks,
        layer_composite: &'b mut LayerComposite,
        size: Size,
        tile: UnwrappedTileID,
    ) -> PaintParameters<'b> {
        let proj_matrix = &transform.proj_matrix;
        PaintParameters {
            context: &mut *self.context,
            open_pass: None,
            open_pass_suspends: false,
            transform_params: transform,
            view: &transform.view,
            camera_moving: self.camera_moving,
            time_point: self.time_point,
            collision_shapes: self.collision_shapes,
            light: self.light,
            pass: Pass::Opaque,
            pixel_ratio: self.pixel_ratio,
            renderable_size: size,
            pixels_to_gl_units: [
                (proj_matrix.x_axis.x / transform.pixel_scale) as f32,
                (proj_matrix.y_axis.y / transform.pixel_scale) as f32,
            ],
            clip_masks,
            layer_composite,
            composites_with_frame_depth: false,
            tile_clipping_mask_ids: VecMap::new(),
            next_stencil_id: 1,
            drape_tile: Some(tile),
            shared_target_size: None,
            drape_lit: false,
            current_layer: 0,
            depth_layout: LayerDepthLayout::default(),
            terrain: false,
            ground: None,
            shadow: None,
            depth_test_cutoff: 0,
            opaque_pass_cutoff: 0,
            // A drape draws no symbols, and keeps no fade of theirs.
            symbol_fade_change: 1.0,
            scissor_rect: Scissor::whole(size),
            draw_epochs: self.draw_epochs,
            lent_transform: None,
        }
    }

    /// The frame as a layer reads it, to make its draws.
    #[must_use]
    pub(crate) fn frame(&self) -> LayerFrame<'a> {
        LayerFrame {
            view: self.view,
            transform_params: self.transform_params,
            camera_moving: self.camera_moving,
            light: self.light,
            pixel_ratio: self.pixel_ratio,
            renderable_size: self.renderable_size,
            pixels_to_gl_units: self.pixels_to_gl_units,
            terrain: self.terrain,
            composites_with_frame_depth: self.composites_with_frame_depth,
            ground: self.ground.clone(),
            shadow: self.shadow.clone(),
            time_point: self.time_point,
            placement_fade: self.symbol_fade_change,
            collision_shapes: self.collision_shapes,
            clip_depth: self.context.caps().clip_depth,
            into: if self.drape_tile.is_some() { DrawsInto::Drape { lit: self.drape_lit } } else { DrawsInto::Map },
        }
    }

    /// What every draw of the encode reads of its frame: the target's size
    /// and the pixels' scale, the camera and the frame's values.
    #[must_use]
    pub(crate) fn global_paint_params(&self) -> GlobalPaintParamsUBO {
        GlobalPaintParamsUBO {
            units_to_pixels: [1.0 / self.pixels_to_gl_units[0], 1.0 / self.pixels_to_gl_units[1]],
            world_size: [self.renderable_size.width as f32, self.renderable_size.height as f32],
            camera_to_center_distance: self.view.camera_to_center_distance() as f32,
            symbol_fade_change: self.symbol_fade_change,
            aspect_ratio: self.view.size().aspect_ratio(),
            pixel_ratio: self.pixel_ratio,
            map_zoom: self.view.zoom() as f32,
            shows_horizon: i32::from(self.view.shows_horizon()),
            pad2: 0.0,
            pad3: 0.0,
        }
    }

    /// The paint parameters that the frame's draws read instead of the
    /// context's global ones, which the renderer writes for the map's: a
    /// drape's own, or a scaled shared target's.
    #[must_use]
    pub(crate) fn own_paint_params(&self) -> Option<GlobalPaintParamsUBO> {
        if self.drape_tile.is_some() {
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
        self.open_pass.map(|pass| (pass.size, pass.targets))
    }

    /// Where draws draw now, `None` outside a pass.
    pub(crate) fn draw_target(&self) -> Option<DrawTarget> {
        let (size, targets) = self.pass_target()?;
        let clamped = self.scissor_rect.clamp(size);
        Some(DrawTarget { size, targets, scissor: (!clamped.is_empty()).then_some(clamped) })
    }

    /// Begins `pass` on `gpu`, the context's, which draws then draw
    /// into. A composited draw group can end it and resume it, where the
    /// layer composite composites any.
    pub(crate) fn begin_pass(&mut self, gpu: &mut dyn Gpu, pass: OpenPass) -> Result<(), GpuError> {
        let suspends = self.layer_composite.composites_any();
        self.begin(gpu, pass, suspends)
    }

    /// Begins a self-contained pass on `gpu` that neither composites nor
    /// restarts for stencil clears, honoring its own depth/stencil store ops.
    pub(crate) fn begin_self_contained_pass(&mut self, gpu: &mut dyn Gpu, pass: OpenPass) -> Result<(), GpuError> {
        gpu.begin_pass(&pass.desc())?;
        self.open_pass = Some(pass);
        self.open_pass_suspends = false;
        Ok(())
    }

    /// Begins `pass` on `gpu`, the context's, which a composited draw group
    /// can end and resume where `suspends`.
    fn begin(&mut self, gpu: &mut dyn Gpu, pass: OpenPass, suspends: bool) -> Result<(), GpuError> {
        gpu.begin_pass(&self.resumable(&pass, suspends))?;
        self.open_pass = Some(pass);
        self.open_pass_suspends = suspends;
        Ok(())
    }

    /// The desc of `pass`, storing the depth and stencil that a pass that
    /// resumes it loads, whatever `pass` does with them: the depth where
    /// [`clear_stencil`](Self::clear_stencil) restarts the pass
    /// ([`StencilClearMethod::NewPass`]), which clears the stencil, and both
    /// where a composited draw group can end the pass and resume it, where
    /// `suspends`.
    fn resumable(&self, pass: &OpenPass, suspends: bool) -> PassDesc<'static> {
        let mut desc = pass.desc();
        if let Some(attachment) = &mut desc.depth_stencil {
            if suspends || self.context.caps().stencil_clear == StencilClearMethod::NewPass {
                attachment.depth_store = StoreOp::Store;
            }
            if suspends {
                attachment.stencil_store = StoreOp::Store;
            }
        }
        desc
    }

    /// Ends the pass begun on `gpu`, the context's, if any.
    pub(crate) fn end_pass(&mut self, gpu: &mut dyn Gpu) -> Result<(), GpuError> {
        match self.open_pass.take() {
            Some(_) => gpu.end_pass(),
            None => Ok(()),
        }
    }

    /// Ends the pass begun on `gpu`, the context's, and begins one over its
    /// attachments that loads them, with the stencil as `stencil` says.
    fn restart_pass(&mut self, gpu: &mut dyn Gpu, stencil: LoadOp<u32>) {
        let Some(pass) = self.open_pass else {
            return;
        };
        let suspends = self.open_pass_suspends;
        let restarted = self.end_pass(gpu).and_then(|()| self.begin(gpu, pass.loading(stencil), suspends));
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
    /// stencil starts with it cleared and leaves the frame's as it was; one
    /// that draws with the frame's depth and stencil goes on with them.
    pub(crate) fn begin_composited(&mut self, gpu: &mut dyn Gpu, group: SimpleIdentity) -> Option<Composited> {
        let frame = self.open_pass.filter(|_| self.layer_composite.composites(group))?;
        let composite = self.layer_composite.pass(group, &frame)?;
        let own_stencil = !self.layer_composite.draws_with_frame_depth(group);
        let mut drawn = self.end_pass(gpu);
        if drawn.is_ok()
            && let Some(backdrop) = self.layer_composite.backdrop_pass(group)
        {
            drawn = self.begin_pass(gpu, backdrop);
            if drawn.is_ok() {
                if let Err(error) = self.copy_frame(gpu) {
                    self.context.fail(format!("Copying the frame failed: {error}"));
                }
                drawn = self.end_pass(gpu);
            }
        }
        // The group's draws don't end the pass of the layer composite's
        // texture.
        drawn = drawn.and_then(|()| self.begin(gpu, composite, false));
        let began = drawn.is_ok();
        if let Err(error) = drawn {
            self.context.fail(format!("Beginning the layer composite's pass failed: {error}"));
        }
        let frame_stencil = (began && own_stencil).then(|| {
            (std::mem::take(&mut self.tile_clipping_mask_ids), std::mem::replace(&mut self.next_stencil_id, 1))
        });
        Some(Composited { group, frame, began, frame_stencil, unended: Unended })
    }

    /// Gives the pass begun next a stencil of its own, cleared, which holds
    /// no tile's mask, and returns the frame's tile masks and next stencil
    /// value, which [`end_own_stencil`](Self::end_own_stencil) takes back.
    pub(crate) fn begin_own_stencil(&mut self) -> FrameStencil {
        FrameStencil(std::mem::take(&mut self.tile_clipping_mask_ids), std::mem::replace(&mut self.next_stencil_id, 1))
    }

    /// Makes `frame`, the frame's tile masks and next stencil value that
    /// [`begin_own_stencil`](Self::begin_own_stencil) took, those of the
    /// passes again.
    pub(crate) fn end_own_stencil(&mut self, frame: FrameStencil) {
        FrameStencil(self.tile_clipping_mask_ids, self.next_stencil_id) = frame;
    }

    /// Copies the layer composite's frame texture onto the open pass.
    fn copy_frame(&mut self, gpu: &mut dyn Gpu) -> Result<(), GpuError> {
        match self.draw_target() {
            Some(target) => self.layer_composite.copy_frame(gpu, target, self.context),
            None => Ok(()),
        }
    }

    /// Ends the draws `begin_composited` began, and composites what they drew
    /// onto the frame's pass, which this begins again.
    pub(crate) fn end_composited(&mut self, gpu: &mut dyn Gpu, composited: Composited) {
        let Composited { group, frame, began, frame_stencil, unended } = composited;
        std::mem::forget(unended);
        if let Some((tile_clipping_mask_ids, next_stencil_id)) = frame_stencil {
            self.tile_clipping_mask_ids = tile_clipping_mask_ids;
            self.next_stencil_id = next_stencil_id;
        }
        if began && let Err(error) = self.end_pass(gpu) {
            self.context.fail(format!("Ending the layer composite's pass failed: {error}"));
        }
        if let Err(error) = self.begin_pass(gpu, frame.loading(LoadOp::Load)) {
            self.context.fail(format!("Resuming the {} pass failed: {error}", frame.label));
        } else if began && let Some(target) = self.draw_target() {
            // What drew with the frame's depth tested it as it drew, and
            // left its own there, in front of the layer's. The others
            // composite at the depth of the current layer: layers above
            // that drew into the depth buffer hide them.
            let depth = if self.layer_composite.draws_with_frame_depth(group) {
                DepthMode::disabled()
            } else {
                self.depth_mode_for_sublayer(SubLayer::L0, DepthMaskType::ReadOnly)
            };
            self.layer_composite.draw(gpu, target, depth, self.context, group);
        }
    }

    /// Ends the frame's pass, which drew into the layer composite's frame
    /// texture, and begins `present`, which the texture is copied into.
    /// Does nothing where the frame drew into its target.
    pub(crate) fn present_frame(&mut self, gpu: &mut dyn Gpu, present: OpenPass) -> Result<(), GpuError> {
        if self.layer_composite.frame_texture().is_none() {
            return Ok(());
        }
        self.end_pass(gpu)?;
        self.begin_pass(gpu, present)?;
        self.copy_frame(gpu)
    }

    /// Whether the current layer draws in the opaque pass: front to back,
    /// with depth, which the open pass must have; into a color target alone,
    /// layers draw in their order. On the globe, 2D layers are ordered by
    /// draw order alone; their Z is the back-hemisphere clip. Over terrain
    /// they draw flat, on top of it.
    #[must_use]
    pub(crate) fn opaque_pass_enabled_for_layer(&self) -> bool {
        self.current_layer >= self.opaque_pass_cutoff
            && self.open_pass.is_some_and(|pass| pass.targets.depth_stencil.is_some())
            && !self.view.is_globe()
            && !self.terrain
    }

    /// Whether the current 2D layer tests and writes the sublayer depth buffer.
    /// Layers above a `Depth::Off` layer (with no 3D volume below) are kept out
    /// of the opaque pass so they draw after it, while still keeping sublayer
    /// depth testing in the translucent pass.
    #[must_use]
    pub(crate) fn depth_test_enabled_for_layer(&self) -> bool {
        self.current_layer >= self.depth_test_cutoff && !self.view.is_globe() && !self.terrain
    }

    /// Whether flat 2D layers need a non-zero per-sublayer depth span to clip
    /// cleanly at the horizon.
    #[must_use]
    pub(crate) fn needs_horizon_depth_span(&self) -> bool {
        self.view.shows_horizon() && !self.view.is_globe() && !self.terrain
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

        let depth = self.depth_layout.sublayer_depth(self.current_layer, sub_layer).clamp(0.0, 1.0);
        let lo = (depth - self.depth_layout.span).max(0.0);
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
        self.depth_layout.sublayer_depth(self.current_layer, SubLayer::L0)
    }

    #[must_use]
    pub(crate) fn depth_mode_for_3d(&self, mask: DepthMaskType) -> DepthMode {
        DepthMode { func: CompareFunction::LessEqual, mask, range: (0.0, self.depth_layout.range_size) }
    }

    pub(crate) fn clear_stencil(&mut self, gpu: &mut dyn Gpu) {
        self.next_stencil_id = 1;
        self.tile_clipping_mask_ids.clear();

        match self.context.caps().stencil_clear {
            StencilClearMethod::NewPass => self.restart_pass(gpu, LoadOp::Clear(0)),
            StencilClearMethod::Command => {
                if self.open_pass.is_some()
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

    fn draw_clip_masks(&mut self, gpu: &mut dyn Gpu, masks: &[(UnwrappedTileID, i32)]) {
        if let Some(target) = self.draw_target() {
            self.clip_masks.draw(gpu, masks, target, self.context);
        }
    }

    /// Renders the clipping masks of `tile_ids`, unless the stencil buffer
    /// already holds exactly theirs.
    pub(crate) fn render_tile_clipping_masks(&mut self, gpu: &mut dyn Gpu, tile_ids: &[UnwrappedTileID]) {
        let covered = self.tile_clipping_mask_ids.len() == tile_ids.len()
            && self.tile_clipping_mask_ids.keys().zip(tile_ids.iter()).all(|(a, b)| a == b);
        if covered || self.pass_target().is_none() {
            return;
        }

        self.tile_clipping_mask_ids.clear();

        // If the stencil value would overflow, clear the stencil buffer so
        // that none of the new values remain set somewhere in it. Otherwise
        // the masks overwrite it incrementally.
        if self.next_stencil_id as usize + tile_ids.len() > Self::MAX_STENCIL_VALUE as usize {
            self.clear_stencil(gpu);
        }

        let mut masks = Vec::with_capacity(tile_ids.len());
        for tile_id in tile_ids {
            if self.tile_clipping_mask_ids.contains_key(tile_id) {
                continue;
            }
            self.tile_clipping_mask_ids.insert(*tile_id, self.next_stencil_id);
            masks.push((*tile_id, self.next_stencil_id));
            self.next_stencil_id += 1;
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
            if self.tile_clipping_mask_ids.contains_key(tile_id) {
                continue;
            }
            if !run.contains(tile_id) {
                masks.push((*tile_id, 0));
            } else if self.next_stencil_id <= Self::MAX_STENCIL_VALUE {
                self.tile_clipping_mask_ids.insert(*tile_id, self.next_stencil_id);
                masks.push((*tile_id, self.next_stencil_id));
                self.next_stencil_id += 1;
            }
        }
        if !masks.is_empty() {
            self.draw_clip_masks(gpu, &masks);
            self.context.rendering_stats().stencil_updates += 1;
        }
    }

    #[must_use]
    pub(crate) fn stencil_mode_for_clipping(&self, tile_id: &UnwrappedTileID) -> StencilMode {
        let it = self.tile_clipping_mask_ids.get(tile_id);
        debug_assert!(it.is_some());
        Self::clipping_stencil(it.copied().unwrap_or(0b0000_0000))
    }

    /// The stencil of a draw that clips to the tile mask `id`.
    #[must_use]
    pub(crate) fn clipping_stencil(id: i32) -> StencilMode {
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
    pub(crate) fn volume_stencil(id: i32) -> StencilMode {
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
        if self.next_stencil_id + 1 > Self::MAX_STENCIL_VALUE {
            self.clear_stencil(gpu);
        }

        // We're potentially destroying the stencil clipping mask in this
        // pass. That means we'll have to recreate it for the next source if
        // any.
        self.tile_clipping_mask_ids.clear();

        let id = self.next_stencil_id;
        self.next_stencil_id += 1;
        Self::volume_stencil(id)
    }
}
