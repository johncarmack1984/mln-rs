//! Per-frame shadow map state ([`FrameShadow`]) and GPU target lifecycle
//! ([`ShadowPass`]).

use std::rc::Rc;

use glam::DMat4;
use mln_gfx::Size;
use mln_gfx::gpu::{DepthStencilAttachment, Gpu, StoreOp, TargetFormats, TextureFormat};
use mln_gfx::shaders::layer_ubo::ProjectionUBO;
use mln_gfx::texture2d::SamplerState;
use mln_gfx::types::{CompareFunction, TextureFilterType, TextureWrapType};

use super::fit::{ShadowFit, ShadowFrameReceiver, ShadowParams, ShadowTileReceiver};
use crate::camera::View;
use crate::draw::context::Context;
use crate::draw::projection::TileTransform;
use crate::draw::store::{Texture, TextureKey};
use crate::render::light::EvaluatedLight;
use crate::render::paint_parameters::OpenPass;
use crate::render::terrain::TerrainElevation;
use crate::tile::UnwrappedTileID;

/// Depth format for the shadow map: 16-bit normalized depth halves mobile TBDR
/// store bandwidth while giving ~1.5 cm altitude precision per kilometer of slab.
const SHADOW_FORMAT: TextureFormat = TextureFormat::Depth16Unorm;

/// Default shadow map resolution on full-sized hardware-accelerated frames.
const DEFAULT_MAP_SIZE: u32 = 2048;

/// Reduced shadow map resolution for small viewports or CPU rasterizers.
const SMALL_MAP_SIZE: u32 = 1024;

/// A frame's active shadow map, fitted light frustum, and tile-matrix helpers.
///
/// Exposed to layers through [`LayerFrame::shadow`](crate::draw::LayerFrame::shadow)
/// whenever shadows are active for the frame.
pub struct FrameShadow {
    map: Texture,
    fit: ShadowFit,
    view: View,
    epoch: u64,
}

impl FrameShadow {
    /// The frame's `Depth16Unorm` shadow map texture, configured with a linear
    /// `LessEqual` hardware comparison sampler.
    #[must_use]
    pub fn map(&self) -> &Texture {
        &self.map
    }

    /// Scalar shadow parameters (effective intensity, ground darkening, and
    /// receiver biases) for this frame.
    #[must_use]
    pub fn params(&self) -> ShadowParams {
        self.fit.params
    }

    /// Builds a [`ProjectionUBO`] that projects `tile_id` (with `transform`'s
    /// layer translation) into the shadow map's clip space for shadow casting.
    #[must_use]
    pub fn caster_projection(&self, tile_id: &UnwrappedTileID, transform: TileTransform) -> ProjectionUBO {
        self.fit.caster_projection(tile_id, &self.view, transform)
    }

    /// The depth bias that keeps a flat surface from shadowing itself.
    #[must_use]
    pub fn receiver_bias(&self) -> f32 {
        self.fit.receiver_bias
    }

    /// Per-frame affine shadow receiver transform shared by all tiles.
    #[must_use]
    pub fn frame_receiver(&self) -> ShadowFrameReceiver {
        self.fit.frame_receiver
    }

    /// Compact per-tile affine shadow coordinates (`32` bytes) paired with
    /// [`frame_receiver`](Self::frame_receiver).
    #[must_use]
    pub fn tile_receiver(&self, tile_id: &UnwrappedTileID, transform: TileTransform) -> ShadowTileReceiver {
        self.fit.tile_receiver(tile_id, &self.view, transform)
    }

    /// The fitted frustum parameters for engine-internal passes (ground shadows).
    pub(crate) fn fit(&self) -> &ShadowFit {
        &self.fit
    }

    /// Monotonic epoch incremented whenever the shadow map texture or fitted
    /// frustum changes, for `RETAIN_DRAWS` invalidation.
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch
    }
}

/// Owns the renderer's shadow map texture across frames and builds the
/// depth-only shadow pass when shadows are active.
#[derive(Default)]
pub(crate) struct ShadowPass {
    texture: Option<(Texture, u32)>,
    last_fit: Option<(ShadowFit, TextureKey)>,
    epoch: u64,
    active_size: Option<u32>,
    has_casters: bool,
    /// Whether `texture` already holds cleared (empty) depth from a previous
    /// pass with no casters, so subsequent empty frames can skip the pass.
    cleared_empty: bool,
}

impl ShadowPass {
    /// Updates the shadow map for the current frame.
    ///
    /// Returns `None` and releases the shadow map texture when `enabled` is
    /// false (e.g. `MapMode::Tile` or no layer casts shadows) or when the light
    /// produces no visible shadows (`shadow-intensity == 0`,
    /// `light.intensity == 0`, or sun at/below the horizon).
    #[expect(
        clippy::too_many_arguments,
        reason = "shadow pass update takes frame state, elevation slab, and enable flag"
    )]
    pub(crate) fn update(
        &mut self,
        context: &mut Context,
        view: &View,
        light: &EvaluatedLight,
        proj_matrix: &DMat4,
        renderable_size: Size,
        ground: Option<&TerrainElevation>,
        content_elevation_m: (f64, f64),
        enabled: bool,
    ) -> Option<Rc<FrameShadow>> {
        if !enabled {
            self.clear();
            return None;
        }
        let caps = *context.caps();
        let target_size = if caps.cpu_rasterizer || renderable_size.width.max(renderable_size.height) <= 512 {
            SMALL_MAP_SIZE
        } else {
            DEFAULT_MAP_SIZE
        }
        .min(caps.max_texture_size);

        let Some(fit) = ShadowFit::compute(
            view,
            light,
            proj_matrix,
            ground,
            content_elevation_m,
            target_size,
            caps.clip_depth,
            caps.framebuffer_origin,
        ) else {
            self.clear();
            return None;
        };

        let map = self.texture(context, target_size);
        let key = map.key();
        let changed = match &self.last_fit {
            Some((prev_fit, prev_key)) => *prev_fit != fit || *prev_key != key,
            None => true,
        };
        if changed {
            self.epoch = self.epoch.wrapping_add(1);
            self.last_fit = Some((fit.clone(), key));
        }
        self.active_size = Some(target_size);
        self.has_casters = true;

        Some(Rc::new(FrameShadow { map, fit, view: view.clone(), epoch: self.epoch }))
    }

    /// Records whether any layer emitted shadow-caster draws for this frame.
    pub(crate) fn set_has_casters(&mut self, has_casters: bool) {
        self.has_casters = has_casters;
        if has_casters {
            self.cleared_empty = false;
        }
    }

    /// Records that the shadow pass encoded cleanly. When no casters drew,
    /// the shadow map now holds cleared depth so subsequent empty frames can
    /// skip the pass.
    pub(crate) fn finish_pass(&mut self) {
        self.cleared_empty = !self.has_casters;
    }

    /// Marks the shadow map's contents unknown (e.g. after a failed render or
    /// submission) so the next empty frame clears it again.
    pub(crate) fn invalidate(&mut self) {
        self.cleared_empty = false;
    }

    /// Target formats of the depth-only shadow pass when active and casting.
    #[must_use]
    pub(crate) fn targets(&self) -> Option<TargetFormats> {
        self.active_size.filter(|_| self.has_casters).map(|_| TargetFormats::single(None, Some(SHADOW_FORMAT)))
    }

    /// Begins the depth-only shadow pass descriptor, creating the GPU texture if
    /// needed. Returns `None` if shadows are inactive, texture creation fails,
    /// or there are no casters and the shadow map is already cleared empty.
    pub(crate) fn pass(&mut self, gpu: &mut dyn Gpu, context: &mut Context) -> Option<OpenPass> {
        let size = self.active_size?;
        if !self.has_casters && self.cleared_empty {
            return None;
        }
        let (texture, _) = self.texture.as_ref()?;
        let depth_id = match context.create_texture(gpu, texture) {
            Ok(id) => id,
            Err(error) => {
                context.fail(format!("Making the shadow map failed: {error}"));
                return None;
            }
        };
        Some(OpenPass {
            label: "shadow map",
            color: None,
            depth_stencil: Some(DepthStencilAttachment::cleared(depth_id, StoreOp::Store)),
            size: Size::new(size, size),
            targets: TargetFormats::single(None, Some(SHADOW_FORMAT)),
        })
    }

    /// Releases the shadow map texture and marks shadows inactive.
    pub(crate) fn clear(&mut self) {
        if self.last_fit.is_some() {
            self.epoch = self.epoch.wrapping_add(1);
            self.last_fit = None;
        }
        self.texture = None;
        self.active_size = None;
        self.has_casters = false;
        self.cleared_empty = false;
    }

    fn texture(&mut self, context: &mut Context, size: u32) -> Texture {
        match &self.texture {
            Some((texture, made)) if *made == size => texture.clone(),
            _ => {
                self.cleared_empty = false;
                let texture = context.add_texture_with(|texture| {
                    texture.set_size(Size::new(size, size));
                    texture.set_format(SHADOW_FORMAT);
                    texture.set_render_target();
                    texture.set_sampler(SamplerState {
                        filter: TextureFilterType::Linear,
                        wrap_u: TextureWrapType::Clamp,
                        wrap_v: TextureWrapType::Clamp,
                        compare: Some(CompareFunction::LessEqual),
                        ..SamplerState::default()
                    });
                });
                self.texture.insert((texture, size)).0.clone()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use mln_style::PropertyEvaluationParameters;
    use mln_style::geo::LatLng;
    use mln_style::light::Light;
    use mln_style::property::value::PropertyValue;
    use mln_style::size::Size as StyleSize;
    use mln_style::types::{LightAnchorType, Position};

    use super::*;
    use crate::camera::transform::Transform;
    use crate::camera::{CameraOptions, ConstrainMode};
    use crate::draw::fake_gpu::FakeGpu;
    use crate::render::light::RenderLight;

    fn test_view(width: u32, height: u32) -> (View, DMat4) {
        let mut transform = Transform::new(ConstrainMode::HeightOnly);
        let _ = transform.resize(StyleSize::new(width, height));
        transform.jump_to(&CameraOptions {
            center: Some(LatLng::new(0.0, 0.0).unwrap()),
            zoom: Some(16.0),
            pitch: Some(45.0),
            ..CameraOptions::default()
        });
        let view = transform.view().clone();
        let proj = view.projection_matrix_with(view.horizon_near_z(), false);
        (view, proj)
    }

    fn eval_light(intensity: f32, shadow_intensity: f32) -> EvaluatedLight {
        let mut light = Light::new();
        light.properties.anchor.value = PropertyValue::Constant(LightAnchorType::Map);
        light.properties.position.value = PropertyValue::Constant(Position::new([1.5, 250.0, 50.0]));
        light.properties.intensity.value = PropertyValue::Constant(intensity);
        light.properties.shadow_intensity.value = PropertyValue::Constant(shadow_intensity);
        let mut render_light = RenderLight::new(Arc::new(light));
        render_light.evaluate(&PropertyEvaluationParameters::new(16.0));
        render_light.evaluated().clone()
    }

    #[test]
    fn shadow_pass_allocates_nothing_when_disabled_or_zero_intensity() {
        let mut gpu = FakeGpu::default();
        let mut context = Context::new(*gpu.caps());
        let mut pass = ShadowPass::default();
        let (view, proj) = test_view(1024, 1024);

        // shadow-intensity == 0
        let light = eval_light(0.5, 0.0);
        assert!(
            pass.update(&mut context, &view, &light, &proj, Size::new(1024, 1024), None, (0.0, 30.0), true).is_none()
        );
        assert!(pass.targets().is_none());
        assert!(pass.pass(&mut gpu, &mut context).is_none());

        // light.intensity == 0
        let light = eval_light(0.0, 1.0);
        assert!(
            pass.update(&mut context, &view, &light, &proj, Size::new(1024, 1024), None, (0.0, 30.0), true).is_none()
        );
        assert!(pass.pass(&mut gpu, &mut context).is_none());

        // No caster layer (`enabled == false`)
        let light = eval_light(0.6, 1.0);
        assert!(
            pass.update(&mut context, &view, &light, &proj, Size::new(1024, 1024), None, (0.0, 30.0), false).is_none()
        );
        assert!(pass.pass(&mut gpu, &mut context).is_none());

        context.tear_down(&mut gpu);
    }

    #[test]
    fn shadow_pass_allocates_depth16_and_releases_when_disabled() {
        let mut gpu = FakeGpu::default();
        let mut context = Context::new(*gpu.caps());
        let mut pass = ShadowPass::default();
        let light = eval_light(0.6, 1.0);

        // Small viewport -> 1024^2 Depth16Unorm
        let (view_sm, proj_sm) = test_view(256, 256);
        let frame_sm = pass
            .update(&mut context, &view_sm, &light, &proj_sm, Size::new(256, 256), None, (0.0, 30.0), true)
            .expect("active shadow");
        assert_eq!(frame_sm.params().texel_size, 1.0 / SMALL_MAP_SIZE as f32);
        let open = pass.pass(&mut gpu, &mut context).expect("shadow pass");
        assert_eq!(open.size, Size::new(SMALL_MAP_SIZE, SMALL_MAP_SIZE));
        assert_eq!(open.targets, TargetFormats::single(None, Some(TextureFormat::Depth16Unorm)));

        // Full viewport -> 2048^2 Depth16Unorm
        let (view_lg, proj_lg) = test_view(1024, 768);
        let frame_lg = pass
            .update(&mut context, &view_lg, &light, &proj_lg, Size::new(1024, 768), None, (0.0, 30.0), true)
            .expect("active shadow");
        assert_eq!(frame_lg.params().texel_size, 1.0 / DEFAULT_MAP_SIZE as f32);
        let open = pass.pass(&mut gpu, &mut context).expect("shadow pass");
        assert_eq!(open.size, Size::new(DEFAULT_MAP_SIZE, DEFAULT_MAP_SIZE));

        // Disabling releases the texture and bumps epoch
        let prev_epoch = frame_lg.epoch();
        drop(frame_sm);
        drop(frame_lg);
        let off = eval_light(0.6, 0.0);
        assert!(
            pass.update(&mut context, &view_lg, &off, &proj_lg, Size::new(1024, 768), None, (0.0, 30.0), true)
                .is_none()
        );
        assert!(pass.targets().is_none());
        assert!(pass.texture.is_none());
        assert!(pass.epoch > prev_epoch);

        context.tear_down(&mut gpu);
    }

    #[test]
    fn empty_shadow_pass_clears_once_and_skips_until_casters_or_invalidation() {
        let mut gpu = FakeGpu::default();
        let mut context = Context::new(*gpu.caps());
        let mut pass = ShadowPass::default();
        let light = eval_light(0.6, 1.0);
        let (view_sm, proj_sm) = test_view(256, 256);
        let (view_lg, proj_lg) = test_view(1024, 768);

        // First empty frame must clear the newly allocated texture.
        assert!(
            pass.update(&mut context, &view_sm, &light, &proj_sm, Size::new(256, 256), None, (0.0, 30.0), true)
                .is_some()
        );
        pass.set_has_casters(false);
        assert!(pass.targets().is_none());
        assert!(pass.pass(&mut gpu, &mut context).is_some());
        pass.finish_pass();

        // Subsequent steady-state empty frames skip the depth pass completely.
        assert!(
            pass.update(&mut context, &view_sm, &light, &proj_sm, Size::new(256, 256), None, (0.0, 30.0), true)
                .is_some()
        );
        pass.set_has_casters(false);
        assert!(pass.pass(&mut gpu, &mut context).is_none());

        // Recreating the texture at a new size forces one clear again.
        assert!(
            pass.update(&mut context, &view_lg, &light, &proj_lg, Size::new(1024, 768), None, (0.0, 30.0), true)
                .is_some()
        );
        pass.set_has_casters(false);
        assert!(pass.pass(&mut gpu, &mut context).is_some());
        pass.finish_pass();

        assert!(
            pass.update(&mut context, &view_lg, &light, &proj_lg, Size::new(1024, 768), None, (0.0, 30.0), true)
                .is_some()
        );
        pass.set_has_casters(false);
        assert!(pass.pass(&mut gpu, &mut context).is_none());

        // Failed submit invalidates the cleared-empty state.
        pass.invalidate();
        assert!(
            pass.update(&mut context, &view_lg, &light, &proj_lg, Size::new(1024, 768), None, (0.0, 30.0), true)
                .is_some()
        );
        pass.set_has_casters(false);
        assert!(pass.pass(&mut gpu, &mut context).is_some());
        pass.finish_pass();

        // Drawing casters dirties the texture, so the next empty frame clears once.
        assert!(
            pass.update(&mut context, &view_lg, &light, &proj_lg, Size::new(1024, 768), None, (0.0, 30.0), true)
                .is_some()
        );
        pass.set_has_casters(true);
        assert!(pass.targets().is_some());
        assert!(pass.pass(&mut gpu, &mut context).is_some());
        pass.finish_pass();

        assert!(
            pass.update(&mut context, &view_lg, &light, &proj_lg, Size::new(1024, 768), None, (0.0, 30.0), true)
                .is_some()
        );
        pass.set_has_casters(false);
        assert!(pass.pass(&mut gpu, &mut context).is_some());
        pass.finish_pass();

        assert!(
            pass.update(&mut context, &view_lg, &light, &proj_lg, Size::new(1024, 768), None, (0.0, 30.0), true)
                .is_some()
        );
        pass.set_has_casters(false);
        assert!(pass.pass(&mut gpu, &mut context).is_none());

        context.tear_down(&mut gpu);
    }
}
