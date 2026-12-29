//! Engine ground-shadow pass for flat Mercator and globe surfaces (when terrain
//! is not active; terrain samples the shadow map directly in `TERRAIN` under `SHADOWS`).

use std::collections::BTreeMap;

use glam::{DMat4, DVec4};
use mln_gfx::color_mode::{BlendFunction, ColorMode, LinearBlend, Mask, Rgba};
use mln_gfx::cull_face_mode::CullFaceMode;
use mln_gfx::gpu::{ClipDepthRange, CompileJob, Gpu, ShaderKey, TargetFormats};
use mln_gfx::projection_variant::ProjectionVariant;
use mln_gfx::shaders::layer_ubo::ProjectionUBO;
use mln_gfx::types::ColorBlendFactorType;
use mln_gfx::{AttributeDataType, DepthMaskType, DrawMode};
use mln_style::constants::EXTENT;
use mln_style::tile_id::CanonicalTileID;
use smallvec::SmallVec;

use super::pass::FrameShadow;
use super::programs::GROUND_SHADOW;
use super::ubo::{GroundShadowDrawableUBO, GroundShadowPropsUBO};
use crate::draw::context::Context;
use crate::draw::draws::{Depth, Draw, Group};
use crate::draw::indexes::DrawIndexes;
use crate::draw::objects::{DrawGeometry, Mesh, Textures, raw_vertices};
use crate::draw::projection::{SCENE_DEPTH_SETBACK, TileTransform, adjust_clip_depth};
use crate::draw::range::DrawRange;
use crate::draw::store::{Texture, TextureKey};
use crate::draw::vertex_attribute::Uniforms;
use crate::layer::render_layer::{RenderLayer, SceneGeometry};
use crate::render::globe::depth_pass::{
    evict_meshes, globe_ground_cover, globe_ground_geometry, globe_ground_projection,
};
use crate::render::layer_composite::LayerComposite;
use crate::render::light::GroundLight;
use crate::render::paint_parameters::{PaintParameters, TransformParameters};
use crate::render::update_parameters::UpdateParameters;
use crate::tile::OverscaledTileID;

/// Half the globe depth setback (`8` steps of a 24-bit depth buffer):
/// sits strictly behind zero-height roofs (`0` setback) so roofs win the depth
/// test without double darkening, and strictly in front of `GlobeDepthPass`
/// (`16` steps) so the ground shadow passes depth against the globe depth pass.
const GROUND_DEPTH_SETBACK: f64 = 0.5 * SCENE_DEPTH_SETBACK;

/// What a globe tile's ground mesh depends on: zoom and pole adjacency.
type MeshKey = (u8, bool, bool);

/// Draws shadows onto flat Mercator and globe ground surfaces in the
/// translucent pass below the lowest unrouted 3D layer.
#[derive(Default)]
pub(crate) struct GroundShadowPass {
    meshes: GroundMeshes,
    frame: Group,
    /// Apply the shared multiplier before this layer.
    before_layer: usize,
}

#[derive(Default)]
struct GroundMeshes {
    /// Texture key currently bound to cached meshes; rebuilt if the shadow map
    /// texture is reallocated.
    texture_key: Option<TextureKey>,
    /// Single unit quad covering `[0, EXTENT]^2` for flat Mercator ground.
    flat_mesh: Option<Mesh>,
    /// Cached globe tile meshes keyed by `(zoom, touches_north, touches_south)`.
    globe_meshes: BTreeMap<MeshKey, (Mesh, u64)>,
    frames: u64,
}

impl GroundShadowPass {
    /// Updates the ground-shadow draws for the current frame.
    ///
    /// Releases cached meshes and clears draws when `shadow` is `None`, when
    /// `terrain` is active (terrain samples the shadow map directly), or when
    /// ground darkening is effectively zero, so the shadow map texture is not
    /// retained while inactive.
    pub(crate) fn update(
        &mut self,
        gpu: &mut dyn Gpu,
        parameters: &mut PaintParameters<'_>,
        update_parameters: &UpdateParameters,
        background_mix: Option<f32>,
        layers: &mut [Box<dyn RenderLayer>],
        globe_cover: &[OverscaledTileID],
    ) {
        let shadow = parameters.shadow.as_deref().filter(|s| !parameters.terrain && s.params().ground_darkening > 1e-5);
        let receivers = shadow.and_then(|shadow| {
            let draws = |layer: &dyn RenderLayer| !layer.is_routed() && layer.is_renderable();
            // A raised receiver ends shared darkening but ground layers
            // above it can still receive shadows until the first volume.
            let volume = layers.iter().position(|layer| {
                draws(&**layer)
                    && match layer.geometry() {
                        SceneGeometry::Volume => true,
                        SceneGeometry::Planar => layer.casts_shadow(),
                        SceneGeometry::Raised => false,
                    }
            });
            if volume.is_none()
                && !layers.iter().any(|layer| draws(&**layer) && layer.geometry() == SceneGeometry::Raised)
            {
                return None;
            }
            let volume = volume.unwrap_or(layers.len());
            Some((shadow, volume))
        });
        let Some((shadow, volume)) = receivers else {
            if self.meshes.texture_key.is_some() {
                for layer in layers {
                    layer.main_group().ground_shadow = None;
                }
            }
            self.clear();
            return;
        };

        let context = &mut *parameters.context;
        let transform = parameters.transform_params;
        let params = shadow.params();
        let frame_rx = shadow.frame_receiver();
        let light = parameters.light;
        let ground = GroundLight::of(light, &transform.view);
        let darkening = |mix| ground.shadow_darkening_rgb(params.intensity, params.ground_darkening, mix);
        let props = |[r, g, b]: [f32; 3]| GroundShadowPropsUBO {
            shadow_params: [r, g, b, params.depth_bias],
            shadow_filter: [params.penumbra, 0.0, 0.0, 0.0],
            shadow_flat_z: frame_rx.flat_z,
            shadow_globe_row0: frame_rx.globe_rows[0],
            shadow_globe_row1: frame_rx.globe_rows[1],
            shadow_globe_row2: frame_rx.globe_rows[2],
        };

        // One multiply covers the bottom layers while their shadow colors
        // agree. Once they differ, shadow each new source before blending:
        // multiplying the accumulated color would also darken the backdrop.
        // It would darken raised lines too, which take their own shadows.
        let mut shared = background_mix.map(darkening);
        let mut groups = SmallVec::<[&mut Group; 4]>::new();
        self.before_layer = volume;
        for (index, layer) in layers.iter_mut().enumerate() {
            let raised = layer.geometry() == SceneGeometry::Raised;
            let receiver = index < volume && layer.is_renderable() && !layer.is_routed();
            let mix =
                light.resolved_ground_lighting_mix(layer.lighting_mix().unwrap_or(mln_style::interpolate::NO_NUMBER));
            let group = layer.main_group();
            if receiver && raised && group.draws() {
                self.before_layer = self.before_layer.min(index);
            } else if receiver && group.draws() {
                let rgb = darkening(mix);
                let base = shared.get_or_insert(rgb);
                if index >= self.before_layer || base.iter().zip(rgb).any(|(a, b)| (a - b).abs() > 1e-6) {
                    self.before_layer = self.before_layer.min(index);
                    let shadow = group.ground_shadow.get_or_insert_with(Box::default);
                    shadow.block(&props(rgb));
                    groups.push(shadow);
                    continue;
                }
            }
            group.ground_shadow = None;
        }
        self.frame.block(&props(shared.unwrap_or([params.ground_darkening; 3])));

        groups.push(&mut self.frame);
        let key = shadow.map().key();
        if self.meshes.texture_key != Some(key) {
            self.meshes = GroundMeshes { texture_key: Some(key), ..GroundMeshes::default() };
        }

        if transform.view.is_globe() {
            self.meshes.push_globe_draws(context, transform, update_parameters, shadow, globe_cover, &mut groups);
        } else {
            self.meshes.push_flat_draw(context, transform, shadow, &mut groups);
        }
        for group in groups {
            group.finish(gpu, context, None, []);
        }
    }

    pub(crate) fn before_layer(&self) -> usize {
        self.before_layer
    }

    /// Releases cached meshes (and their references to the shadow map texture)
    /// and clears the frame's draws.
    pub(crate) fn clear(&mut self) {
        self.frame.clear();
        self.meshes = GroundMeshes::default();
    }

    /// Whether the pass has draws for the current frame.
    #[must_use]
    pub(crate) fn is_active(&self) -> bool {
        self.frame.draws()
    }

    /// Prepares pipelines for the ground-shadow draws.
    pub(crate) fn prepare_pipelines(
        &self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        layer_composite: &mut LayerComposite,
        targets: TargetFormats,
        spawn: &mut dyn FnMut(CompileJob),
    ) {
        self.frame.prepare_pipelines(gpu, context, layer_composite, targets, false, spawn);
    }

    /// Uploads meshes and per-draw projections for the current frame.
    pub(crate) fn upload(&mut self, gpu: &mut dyn Gpu, context: &mut Context) {
        self.frame.upload(gpu, context, None);
    }

    /// Renders the ground shadow pass into the currently open translucent pass.
    pub(crate) fn render(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>) {
        self.frame.render(gpu, parameters);
    }
}

impl GroundMeshes {
    fn push_flat_draw(
        &mut self,
        context: &mut Context,
        transform: &TransformParameters,
        shadow: &FrameShadow,
        groups: &mut [&mut Group],
    ) {
        let clip_depth = context.caps().clip_depth;
        let mesh = self.flat_mesh.get_or_insert_with(|| flat_ground_mesh(context, shadow.map()));
        let (min_xy, max_xy) = shadow.fit().flat_ground_bounds;
        let side_x = max_xy.x - min_xy.x;
        let side_y = max_xy.y - min_xy.y;
        let extent = f64::from(EXTENT);
        let quad_to_world = DMat4::from_cols(
            DVec4::new(side_x / extent, 0.0, 0.0, 0.0),
            DVec4::new(0.0, side_y / extent, 0.0, 0.0),
            DVec4::new(0.0, 0.0, 1.0, 0.0),
            DVec4::new(min_xy.x, min_xy.y, 0.0, 1.0),
        );
        let mut cam_matrix = transform.near_clipped_proj_matrix * quad_to_world;
        adjust_clip_depth(&mut cam_matrix, GROUND_DEPTH_SETBACK, clip_depth == ClipDepthRange::NegativeOneToOne);
        let matrix = cast_matrix(&cam_matrix);
        let projection = ProjectionUBO { matrix, fallback_matrix: matrix, ..ProjectionUBO::default() };

        let drawable = GroundShadowDrawableUBO {
            shadow_flat: shadow.fit().flat_tile_for_world_matrix(&quad_to_world),
            shadow_globe: [0.0; 4],
        };
        let draw = Draw {
            order: mesh.seq(),
            opaque: false,
            depth: Depth::Volume { mask: DepthMaskType::ReadOnly },
            clip: false,
        };
        let tile = OverscaledTileID::new(0, 0, CanonicalTileID::new(0, 0, 0));
        for group in groups.iter_mut() {
            group.push_at(mesh, tile, &projection, draw, drawable);
        }
    }

    fn push_globe_draws(
        &mut self,
        context: &mut Context,
        transform: &TransformParameters,
        update_parameters: &UpdateParameters,
        shadow: &FrameShadow,
        globe_cover: &[OverscaledTileID],
        groups: &mut [&mut Group],
    ) {
        let map = shadow.map();
        let view = &transform.view;
        let shader = context.shader_key(&GROUND_SHADOW, Uniforms::default(), ProjectionVariant::Globe);
        self.frames += 1;
        let frame_no = self.frames;

        let owned_cover;
        let cover = if globe_cover.is_empty() {
            owned_cover = globe_ground_cover(view, update_parameters);
            owned_cover.as_slice()
        } else {
            globe_cover
        };

        for tile_id in cover {
            let canonical = &tile_id.canonical;
            let key = (canonical.z, canonical.y == 0, canonical.y == (1u32 << canonical.z) - 1);
            let (mesh, last_drawn) = self
                .globe_meshes
                .entry(key)
                .or_insert_with(|| (globe_ground_mesh(context, &shader, canonical, map), frame_no));
            *last_drawn = frame_no;

            let projection_ubo =
                globe_ground_projection(view, Some(&transform.near_clipped_proj_matrix), tile_id, GROUND_DEPTH_SETBACK);
            let tile_rx = shadow.tile_receiver(&tile_id.to_unwrapped(), TileTransform::NONE);
            let drawable = GroundShadowDrawableUBO { shadow_flat: tile_rx.flat, shadow_globe: tile_rx.globe };
            let draw = Draw {
                order: mesh.seq(),
                opaque: false,
                depth: Depth::Volume { mask: DepthMaskType::ReadOnly },
                // Clip with volume stencil so adjacent globe tiles never darken seams twice.
                clip: true,
            };
            for group in groups.iter_mut() {
                group.push_at(mesh, *tile_id, &projection_ubo, draw, drawable);
            }
        }

        evict_meshes(&mut self.globe_meshes, frame_no);
    }
}

/// Multiplicative RGB darkening preserving destination alpha (`dst.rgb *= src.rgb`).
fn multiply_color_mode() -> ColorMode {
    ColorMode {
        blend_function: BlendFunction::Add(LinearBlend {
            src_factor: ColorBlendFactorType::Zero,
            dst_factor: ColorBlendFactorType::SrcColor,
        }),
        blend_color: Rgba::default(),
        mask: Mask { r: true, g: true, b: true, a: false },
    }
}

fn shadow_textures(map: &Texture) -> Textures {
    let mut textures = Textures::default();
    textures[GROUND_SHADOW.texture_slot("shadow_map")] = Some(map.clone());
    textures
}

fn flat_ground_mesh(context: &mut Context, map: &Texture) -> Mesh {
    let shader = context.shader_key(&GROUND_SHADOW, Uniforms::default(), ProjectionVariant::Mercator);
    let e = EXTENT as i16;
    let vertices: [[i16; 2]; 4] = [[0, 0], [e, 0], [e, e], [0, e]];
    let indices: Vec<u16> = vec![0, 1, 2, 0, 2, 3];
    let geometry = DrawGeometry {
        vertices: raw_vertices(
            "pos",
            bytemuck::cast_slice(&vertices).to_vec(),
            vertices.len(),
            AttributeDataType::Short2,
        ),
        vertex_count: vertices.len(),
        mode: DrawMode::Triangles(),
        ranges: vec![DrawRange::indexes(indices.len())],
        indexes: DrawIndexes::new(indices),
        instances: None,
    };
    Mesh::new(context, shader, multiply_color_mode(), CullFaceMode::disabled(), geometry, shadow_textures(map))
}

fn globe_ground_mesh(context: &mut Context, shader: &ShaderKey, canonical: &CanonicalTileID, map: &Texture) -> Mesh {
    Mesh::new(
        context,
        shader.clone(),
        multiply_color_mode(),
        CullFaceMode::back_ccw(),
        globe_ground_geometry(canonical),
        shadow_textures(map),
    )
}

fn cast_matrix(matrix: &DMat4) -> [f32; 16] {
    matrix.to_cols_array().map(|v| v as f32)
}
