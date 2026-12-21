//! The `org.maplibre.mlnrs.plugin.particle-overlay` layer plugin implementation.

use std::sync::{Arc, OnceLock};

use mln_plugin::{
    Alignment, AttributeFormat, ColorMode, Composite, CullFaceMode, DrawMode, DrawOptions, DrawRange, Draws, Error,
    EvaluateCx, EvaluatedLayer, Evaluation, Host, LayerBlend, LayerDesc, LayerInput, LayerInstance, LayerPlugin, Mesh,
    MeshDesc, PrepareCx, Program, ProjectionVariant, RenderPasses, Resources, Result, TerrainMode, TextureSlot,
    TileOrder, TileTransform, VertexAttribute, VertexBinding, VertexBuffer,
};

use crate::camera::{overlay_camera_state, quantized_instance_count, target_count_for_viewport};
use crate::program::{ParticleOverlayUbo, create_program};
use crate::schema::{
    OVERLAY_PROPERTIES, OverlayProps, SLOT_IMAGE, SLOT_LAYER_BLEND, SLOT_TIME, layer_blend_from_index,
    overlay_has_motion, overlay_is_visible,
};
use crate::sprite::{QUAD_CORNERS, SpriteCache, UnitQuad};
use crate::travel::{Rates, SimTime, Travel};

/// The style layer type name for [`ParticleOverlayPlugin`].
pub const LAYER_TYPE: &str = "org.maplibre.mlnrs.plugin.particle-overlay";

/// Layer plugin for `org.maplibre.mlnrs.plugin.particle-overlay`.
///
/// Register it on an in-process registry with
/// `RegistryBuilder::add_layer_plugin(ParticleOverlayPlugin::new())` (or
/// [`crate::register`]) or over the C Plugin ABI with
/// `mln_plugin_c::RegistryBuilder::register_layer(ParticleOverlayPlugin::new())`.
#[derive(Debug, Default)]
pub struct ParticleOverlayPlugin {
    /// Set by [`LayerPlugin::init`].
    shared: Option<Shared>,
}

/// What every layer of one registration shares.
#[derive(Clone, Debug)]
struct Shared {
    program: Program,
    slots: TextureSlots,
    /// The frame clock reading every live layer measures its simulation time
    /// from, set on the first live frame of any of them. Sharing it keeps
    /// layers with the same seed and motion in step whenever each was added,
    /// and it keeps the `f32` time the shaders read small.
    clock_origin_ns: Arc<OnceLock<i64>>,
}

/// The slots of the overlay program's textures.
#[derive(Clone, Copy, Debug)]
struct TextureSlots {
    sprite: TextureSlot,
    ground_depth: TextureSlot,
}

impl ParticleOverlayPlugin {
    /// Creates an uninitialized `org.maplibre.mlnrs.plugin.particle-overlay` plugin ready to
    /// register.
    #[must_use]
    pub const fn new() -> Self {
        Self { shared: None }
    }
}

/// Per-layer render-thread instance for [`ParticleOverlayPlugin`].
pub struct ParticleOverlayInstance {
    program: Program,
    slots: TextureSlots,
    quad: UnitQuad,
    slots_buffer: Option<(u32, VertexBuffer)>,
    mesh: Option<(ProjectionVariant, u32, Mesh)>,
    sprites: SpriteCache,
    clock_origin_ns: Arc<OnceLock<i64>>,
    travel: Travel,
}

impl ParticleOverlayInstance {
    fn ensure_mesh(&mut self, res: &mut Resources<'_>, variant: ProjectionVariant, instance_count: u32) -> Result<()> {
        let needs_new = !matches!(&self.mesh, Some((v, n, _)) if *v == variant && *n == instance_count);
        if !needs_new {
            return Ok(());
        }

        if !matches!(&self.slots_buffer, Some((cap, _)) if *cap >= instance_count) {
            let slots: Vec<f32> = (0..instance_count).map(|i| i as f32).collect();
            let vb = res.create_vertices(bytemuck::cast_slice(&slots), slots.len(), size_of::<f32>() as u32)?;
            self.slots_buffer = Some((instance_count, vb));
        }
        let Some((_, slots_vb)) = &self.slots_buffer else {
            return Err(Error::invalid_state("particle slot buffer was not initialized"));
        };
        let quad_vb = self.quad.get_or_init(res)?;
        let quad_ib = res.quad_indexes()?;

        let vertex_attrs = [VertexAttribute::new("corner", AttributeFormat::Short2, 0)];
        let vertex_bindings = [VertexBinding {
            buffer: quad_vb,
            stride: size_of::<[i16; 2]>() as u32,
            first_vertex: 0,
            attributes: &vertex_attrs,
        }];
        let instance_attrs = [VertexAttribute::new("slot", AttributeFormat::Float, 0)];
        let instance_bindings = [VertexBinding {
            buffer: slots_vb,
            stride: size_of::<f32>() as u32,
            first_vertex: 0,
            attributes: &instance_attrs,
        }];
        let ranges = [DrawRange { first_index: 0, index_count: 6, base_vertex: 0, first_instance: 0, instance_count }];

        let mesh = res.create_mesh(&MeshDesc {
            program: &self.program,
            projection_variant: variant,
            extra_defines: &[],
            paint_attributes: None,
            color_mode: ColorMode::AlphaBlended,
            cull_face_mode: CullFaceMode::DISABLED,
            draw_mode: DrawMode::Triangles,
            vertex_bindings: &vertex_bindings,
            vertex_count: QUAD_CORNERS.len(),
            instance_bindings: &instance_bindings,
            indexes: &quad_ib,
            ranges: &ranges,
            textures: &[],
        })?;
        self.mesh = Some((variant, instance_count, mesh));
        Ok(())
    }
}

impl LayerPlugin for ParticleOverlayPlugin {
    type Instance = ParticleOverlayInstance;

    fn desc(&self) -> LayerDesc<'_> {
        LayerDesc {
            name: LAYER_TYPE,
            input: LayerInput::Frame,
            tile_order: TileOrder::ById,
            terrain_mode: TerrainMode::StandsHidingBehindGround,
            is_volume: false,
            properties: OVERLAY_PROPERTIES,
            reports_content_elevation: false,
            reads_style_images: true,
            participates_in_placement: false,
        }
    }

    fn init(&mut self, host: &Host<'_>) -> Result<()> {
        let program = create_program(host)?;
        let slots = TextureSlots {
            sprite: program.texture_slot("sprite_tex")?,
            ground_depth: program.texture_slot("ground_depth")?,
        };
        self.shared = Some(Shared { program, slots, clock_origin_ns: Arc::default() });
        Ok(())
    }

    fn create_instance(&self, _evaluated: EvaluatedLayer<'_>) -> Result<Self::Instance> {
        let Shared { program, slots, clock_origin_ns } = self
            .shared
            .clone()
            .ok_or_else(|| Error::invalid_state("ParticleOverlayPlugin::init must run before create_instance"))?;
        Ok(ParticleOverlayInstance {
            program,
            slots,
            quad: UnitQuad::default(),
            slots_buffer: None,
            mesh: None,
            sprites: SpriteCache::default(),
            clock_origin_ns,
            travel: Travel::default(),
        })
    }
}

impl LayerInstance for ParticleOverlayInstance {
    type TileResources = ();

    fn evaluate(&mut self, cx: EvaluateCx<'_>) -> Evaluation {
        let evaluated = cx.evaluated();
        if !overlay_is_visible(evaluated) {
            return Evaluation::passes(RenderPasses::NONE);
        }
        let particle_time = evaluated.paint_f32(SLOT_TIME).unwrap_or(-1.0);
        let animated = overlay_has_motion(evaluated)
            && (!particle_time.is_finite() || particle_time < 0.0)
            && cx.time_point_ns().is_some();
        let layer_blend = layer_blend_from_index(evaluated.paint_enum(SLOT_LAYER_BLEND).unwrap_or(0));
        let blends = layer_blend != LayerBlend::Normal;
        let reads_backdrop = !matches!(layer_blend, LayerBlend::Normal | LayerBlend::Screen | LayerBlend::PlusLighter);
        Evaluation {
            passes: RenderPasses::TRANSLUCENT,
            needs_repaint: animated,
            reads_backdrop,
            blends,
            ..Evaluation::default()
        }
    }

    fn prepare(&mut self, cx: &mut PrepareCx<'_, Self::TileResources>, draws: &mut Draws<'_>) {
        let evaluated = cx.evaluated();
        if !overlay_is_visible(evaluated) {
            return;
        }

        let frame = cx.frame();
        let finfo = frame.info();
        let vinfo = frame.view().info();
        let elapsed_ns = finfo.time_point_ns.map(|ns| {
            let origin = *self.clock_origin_ns.get_or_init(|| ns);
            ns.saturating_sub(origin)
        });
        let props = OverlayProps::read(evaluated);
        let rates = Rates::new(&props);

        let ratio = f64::from(finfo.pixel_ratio.max(1e-6));
        let viewport_w = f64::from(finfo.width) / ratio;
        let viewport_h = f64::from(finfo.height) / ratio;
        let target_count =
            target_count_for_viewport(props.density, viewport_w, viewport_h, vinfo.camera_to_center_distance);
        let instance_count = quantized_instance_count(target_count);
        if instance_count == 0 {
            return;
        }

        let image_name = evaluated.paint_str(SLOT_IMAGE).unwrap_or("");
        let Ok(Some(sprite)) = self.sprites.resolve(cx, image_name) else {
            return;
        };

        let variant = cx.projection_variant();
        let ground_depth = frame.ground_depth_texture();
        let mut res = cx.resources();
        if self.ensure_mesh(&mut res, variant, instance_count).is_err() {
            return;
        }
        let Some((_, _, mesh)) = &self.mesh else {
            return;
        };
        let _ = mesh.set_texture(&mut res, self.slots.sprite, Some(&sprite.texture));
        let _ = mesh.set_texture(&mut res, self.slots.ground_depth, ground_depth.as_ref());

        let (basis, lattice) = overlay_camera_state(frame);
        let totals =
            self.travel.advance(rates, SimTime::new(props.fixed_time_s, elapsed_ns), f64::from(lattice.eye[3]));
        let Ok(projection) = frame.tile_projection(
            basis.center_tile,
            TileTransform { translate_anchor: Alignment::Map, ..TileTransform::default() },
        ) else {
            return;
        };
        let screen = [
            finfo.pixels_to_gl_units[0],
            finfo.pixels_to_gl_units[1],
            vinfo.camera_to_center_distance as f32,
            finfo.pixel_ratio,
        ];
        let ubo = ParticleOverlayUbo::build(&basis, &lattice, screen, target_count, &props, &totals, &sprite);

        let mut main = draws.main();
        if props.layer_blend != LayerBlend::Normal {
            let _ = main.set_composite(Composite { opacity: 1.0, blend: props.layer_blend, frame_depth: false });
        }
        let _ = main.set_block(&self.program, "props", bytemuck::bytes_of(&ubo));
        let _ = main.push_at(mesh, basis.center_tile, &projection, DrawOptions::default(), &[]);
    }
}
