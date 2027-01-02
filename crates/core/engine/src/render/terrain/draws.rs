//! Draws for the terrain surface, one per tile and drape stack. A depth
//! prepass occludes 3D layers that precede the surface. Layers that sample
//! ground depth get a separate texture of eye distances.

use mln_gfx::color_mode::ColorMode;
use mln_gfx::cull_face_mode::CullFaceMode;
use mln_gfx::gpu::{Gpu, ShaderKey};
use mln_gfx::projection_variant::ProjectionVariant;
use mln_gfx::shaders::bindings::TextureSlot;
use mln_gfx::shaders::program::{Define, Program};
use mln_gfx::{AttributeDataType, DepthMaskType, DrawMode};
use mln_style::crs::LocalGroundFrame;
use mln_style::tile_id::CanonicalTileID;

use super::mesh::{TerrainMesh, TerrainVertex};
use super::{DemBindings, DrapeStacks, Drapes, Surface, TerrainCover};
use crate::camera::View;
use crate::draw::context::Context;
use crate::draw::draws::{Depth, Draw, Group};
use crate::draw::indexes::Indexes;
use crate::draw::objects::{DrawGeometry, Mesh, Textures};
use crate::draw::projection::{TileTransform, needs_depth_remap};
use crate::draw::range::DrawRange;
use crate::draw::store::IndexBuffer;
use crate::draw::vertex_attribute::{SharedAttribute, Uniforms, VertexAttributeArray};
use crate::draw::vertices::VertexBuffer;
use crate::layer::layer_drawing::RawTileMap;
use crate::render::light::GroundLight;
use crate::render::paint_parameters::PaintParameters;
use crate::render::shadow::{FrameShadow, SHADOWS_DEFINE};
use crate::render::terrain::programs;
use crate::render::terrain::ubo::{TerrainDrawableUBO, TerrainSurfaceUBO};

/// The slots of the programs' textures that the draws bind.
const SHADOW_MAP_SLOT: TextureSlot = programs::TERRAIN.texture_slot("shadow_map");
const GROUND_DEM_SLOT: TextureSlot = programs::TERRAIN.texture_slot("ground_dem");
const DRAPE_SLOT: TextureSlot = programs::TERRAIN.texture_slot("drape");
const DRAPE_BELOW_SLOT: TextureSlot = Program::texture_slot_in(programs::COMPOSITE_TEXTURES, "drape_below");
const DRAPE_ABOVE_SLOT: TextureSlot = Program::texture_slot_in(programs::COMPOSITE_TEXTURES, "drape_above");
/// Terrain defines toggled by name via [`Program::define_index`] on each
/// stack's surface program (no-op if a custom [`SurfaceShading::program`] does
/// not declare the define).
const TERRAIN_SHADOWS: Define = programs::TERRAIN.define(SHADOWS_DEFINE);
const TERRAIN_LIGHTING: Define = programs::TERRAIN.define(programs::LIGHTING_DEFINE);

const _: () = {
    assert!(Program::texture_slot_in(programs::COMPOSITE_TEXTURES, "shadow_map").index() == SHADOW_MAP_SLOT.index());
    assert!(Program::texture_slot_in(programs::COMPOSITE_TEXTURES, "drape").index() == DRAPE_SLOT.index());
    assert!(Program::texture_slot_in(programs::COMPOSITE_TEXTURES, "ground_dem").index() == GROUND_DEM_SLOT.index());
};

/// A grid, in the context's stores.
struct SharedMesh {
    /// Whether it has skirts.
    skirts: bool,
    /// Whether it has a cap to the north and to the south pole.
    poles: [bool; 2],
    vertices: VertexBuffer,
    vertex_count: usize,
    indexes: IndexBuffer,
    index_count: usize,
}

/// The draws of the terrain's tiles for one stack of draped layers.
#[derive(Default)]
struct StackDraws {
    /// The surface program that `tiles` were built with.
    program: Option<&'static Program>,
    /// Optional custom surface shader define that `tiles` were built with.
    shader_define: Option<Define>,
    /// The mesh of each tile's draw.
    tiles: RawTileMap,
    /// The frame's draws of them.
    frame: Group,
}

/// How the draws and grids were made: the projection variant and whether their
/// grids have skirts.
type BuiltFor = (ProjectionVariant, bool);

/// Reusable per-frame scratch buffers for [`TerrainDraws::update`].
#[derive(Default)]
struct DrawsScratch {
    cover_ids: Vec<CanonicalTileID>,
    stack_shaders: Vec<ShaderKey>,
    stack_roles: Vec<StackRole>,
    stack_shadings: Vec<Option<&'static mut dyn super::SurfaceShading>>,
}

/// Reuses an emptied `Vec`'s heap allocation across lifetime erasure without
/// `unsafe` via `std::vec::Vec`'s in-place `FromIterator` specialization.
fn recycle_empty<T, U>(mut vec: Vec<T>) -> Vec<U> {
    vec.clear();
    vec.into_iter().filter_map(|_| None).collect()
}

/// The draws of the terrain's tiles, a set for each stack, which draw in the
/// translucent pass, a set of the surface's depth and one of the ground's
/// depth, where the frame draws them, nearest the center first,
/// testing and writing the 3D depth range. The sets share the grids, the
/// DEM textures and each tile's projection and DEM coordinates.
#[derive(Default)]
pub(crate) struct TerrainDraws {
    /// The draws of each of the frame's stacks.
    stacks: Vec<StackDraws>,
    /// The draws of the surface's depth, depth-only, which draw before the
    /// frame's layers ([`TerrainDraws::render_depth`]): the same draws as
    /// the stacks', so the same depth.
    depth: Option<StackDraws>,
    /// The draws of the ground's depth into its texture
    /// ([`TerrainDraws::render_ground`]).
    ground: Option<StackDraws>,
    /// The skirtless terrain surface viewed from the sun.
    shadow: Option<StackDraws>,
    /// The grids the draws hold: on the globe, the tiles of the first and
    /// last rows draw grids with caps to the poles.
    meshes: Vec<SharedMesh>,
    /// How the draws and the grids were made.
    built_for: Option<BuiltFor>,
    /// Whether the backend failed to make the surface's shader the last
    /// time a frame asked for it.
    failed: bool,
    scratch: DrawsScratch,
}

impl TerrainDraws {
    /// Prepare the surface and the requested depth passes. Release their
    /// resources when the frame has no terrain cover.
    pub(crate) fn update(
        &mut self,
        gpu: &mut dyn Gpu,
        parameters: &mut PaintParameters<'_>,
        cover: Option<(&TerrainCover, &DemBindings)>,
        surface: Surface,
        (drapes, lights, layers): (&Drapes, &DrapeStacks, &mut [Box<dyn crate::layer::render_layer::RenderLayer>]),
        (depth_first, ground): (bool, bool),
    ) {
        let stacks = drapes.stacks();
        let draws = stacks > 0 || ground || parameters.shadow.is_some();
        let has_shadows = parameters.shadow.as_deref().is_some_and(|shadow| shadow.params().ground_darkening > 1e-5);
        let has_lighting = (0..stacks).any(|s| lights.lighting_mix(s) > 0.0);
        let shaders = cover
            .filter(|_| draws)
            .and_then(|_| self.shaders(gpu, parameters.context, parameters.view(), has_shadows, has_lighting));
        let (Some((cover, dems)), Some([surface_shader, depth_shader])) = (cover, shaders) else {
            self.stacks.clear();
            self.depth = None;
            self.ground = None;
            self.shadow = None;
            self.meshes.clear();
            self.built_for = None;
            return;
        };

        let mut stack_shadings: Vec<Option<&mut dyn super::SurfaceShading>> =
            recycle_empty(std::mem::take(&mut self.scratch.stack_shadings));
        stack_shadings.resize_with(stacks, || None);
        {
            let frame = parameters.frame();
            for (layer_idx, layer) in layers.iter_mut().enumerate() {
                if let Some(stack_idx) = (0..stacks).find(|&s| lights.lit_layer(s) == Some(layer_idx)) {
                    stack_shadings[stack_idx] = layer.surface_shading(&frame);
                }
            }
        }
        let cull_face_mode = CullFaceMode::back_ccw();
        let (view, proj_matrix) = (parameters.view(), &parameters.transform_params.proj_matrix);
        let shadow = parameters.shadow.as_deref();
        let context = &mut *parameters.context;
        let proj_variant = variant(view);
        let built_for = (proj_variant, surface.skirts);
        if self.built_for != Some(built_for) {
            // The draws hold the other variant's shader or the other grids.
            self.stacks.clear();
            self.depth = None;
            self.ground = None;
            self.shadow = None;
            self.meshes.clear();
            self.built_for = Some(built_for);
        }

        let remap_clip_z = needs_depth_remap(view, context.caps().clip_depth());
        self.stacks.resize_with(stacks, StackDraws::default);
        stack_roles(&stack_shadings, lights, &mut self.scratch.stack_roles);
        if stack_shadings.iter().any(Option::is_some) {
            self.scratch.cover_ids.clear();
            self.scratch.cover_ids.extend(cover.tiles.iter().map(|tile| tile.id.canonical));
        }
        self.scratch.stack_shaders.clear();
        for (stack_idx, stack) in self.stacks.iter_mut().enumerate() {
            let (program, shader_define) = match &mut stack_shadings[stack_idx] {
                Some(shading) => {
                    shading.set_tiles(&self.scratch.cover_ids, view.world());
                    if let StackRole::Composite { below, above } = self.scratch.stack_roles[stack_idx] {
                        shading.set_composite_neighbors(below.is_some(), above.is_some());
                    }
                    (shading.program(), shading.shader_define())
                }
                None => (&programs::TERRAIN, None),
            };
            if stack.program != Some(program) || stack.shader_define != shader_define {
                stack.tiles.clear();
                stack.program = Some(program);
                stack.shader_define = shader_define;
            }
            let key = if std::ptr::eq(program, &raw const programs::TERRAIN) {
                surface_shader.clone()
            } else {
                let mut key = context.shader_key(program, Uniforms::default(), proj_variant);
                if let Some(define) = shader_define {
                    key = key.with_define(define);
                }
                key
            };
            self.scratch.stack_shaders.push(key);
        }
        for (set, wanted) in
            [(&mut self.depth, depth_first), (&mut self.ground, ground), (&mut self.shadow, shadow.is_some())]
        {
            if !wanted {
                *set = None;
            } else if set.is_none() {
                *set = Some(StackDraws::default());
            }
        }
        for (stack_idx, stack) in self.stacks.iter_mut().enumerate() {
            if matches!(self.scratch.stack_roles[stack_idx], StackRole::Absorbed) {
                stack.tiles.clear();
            } else {
                stack.tiles.set_tiles(cover.tiles.iter().map(|tile| tile.id));
            }
        }
        for stack in [&mut self.depth, &mut self.ground, &mut self.shadow].into_iter().flatten() {
            stack.tiles.set_tiles(cover.tiles.iter().map(|tile| tile.id));
        }
        let ground_light = GroundLight::of(parameters.light, view);
        let mut tile_block = Vec::new();
        for (index, tile) in cover.tiles.iter().enumerate() {
            let bound = tile.dem.and_then(|(id, coords)| Some((dems.dem(&id)?, id.canonical.z, coords)));
            let (dem_texture, dem_coords, dem_scale) = match bound {
                Some(((texture, dim), dem_z, coords)) => {
                    let scale = if has_lighting && dim > 0 {
                        dem_texel_scale(tile.id.canonical, dem_z, dim, view.world())
                    } else {
                        [0.0; 4]
                    };
                    (texture, [coords.scale, coords.offset[0], coords.offset[1], dim as f32], scale)
                }
                None => (dems.flat(), [0.0; 4], [0.0; 4]),
            };
            let unwrapped = tile.id.to_unwrapped();
            let projection = view.projection_data_with(&unwrapped, proj_matrix).ubo_with_depth(0.0, remap_clip_z);
            let shadow_tile = shadow.map(|shadow| shadow.tile_receiver(&unwrapped, TileTransform::NONE));
            let shadow_map = shadow.map(FrameShadow::map);
            // The ground's depth is the surface's without the skirts, which
            // fill the cracks between tiles: a skirt that the camera sees
            // edge-on draws the depth of no ground, as a rasterizer makes it.
            let poles = poles(view, tile.id.canonical);
            let surface_mesh = mesh(&mut self.meshes, context, surface.skirts, poles);
            let ground_mesh =
                (self.ground.is_some() || self.shadow.is_some()).then(|| mesh(&mut self.meshes, context, false, poles));
            let meshes = &self.meshes;
            for (set, draws) in sets(&mut self.stacks, &mut self.depth, &mut self.ground, &mut self.shadow) {
                let mut tiles = draws.tiles.view_mut::<Mesh>();
                let Some(mut entry) = tiles.entry(&tile.id) else {
                    continue;
                };
                // Where a stack draws nothing in the tile, it has no drape
                // and no draw, but the first stack's draw writes the depth
                // the stacks above test, so it draws transparent there. The
                // surface depth's draws write depth only.
                let mut drape_coords = [1.0, 0.0, 0.0, 0.0];
                let mut neighbor_below = None;
                let mut neighbor_above = None;
                let stack_shadow = matches!(set, Set::Stack(_)) && has_shadows;
                let stack_lighting = set.stack().is_some_and(|s| lights.lighting_mix(s) > 0.0);
                let draw = if matches!(set, Set::Ground | Set::Shadow) {
                    let Some(mesh) = ground_mesh.map(|index| &meshes[index]) else {
                        continue;
                    };
                    let (color, cull) = if matches!(set, Set::Shadow) {
                        (ColorMode::disabled(), CullFaceMode::disabled())
                    } else {
                        (ColorMode::unblended(), cull_face_mode)
                    };
                    let Some(draw) =
                        entry.get_or_insert_with(|| mesh_objects(context, &depth_shader, color, mesh, cull))
                    else {
                        continue;
                    };
                    draw
                } else {
                    let (drape, below_tex, above_tex, shader, color_mode) = match set {
                        Set::Stack(stack) => match self.scratch.stack_roles[stack] {
                            StackRole::Absorbed => continue,
                            StackRole::Composite { below, above } => {
                                let lit_drape = drapes.texture(stack, &tile.id);
                                let below_drape = below.and_then(|n| drapes.texture(n, &tile.id));
                                let above_drape = above.and_then(|n| drapes.texture(n, &tile.id));
                                let writes_base_depth = stack == 0 || below == Some(0);
                                if lit_drape.is_none()
                                    && below_drape.is_none()
                                    && above_drape.is_none()
                                    && !writes_base_depth
                                {
                                    entry.set(None);
                                    continue;
                                }
                                let primary = lit_drape.unwrap_or((dems.flat(), [1.0, 0.0, 0.0, 0.0]));
                                let below_tex = match below_drape {
                                    Some((tex, coords)) => {
                                        neighbor_below = Some(coords);
                                        tex
                                    }
                                    None => dems.flat(),
                                };
                                let above_tex = match above_drape {
                                    Some((tex, coords)) => {
                                        neighbor_above = Some(coords);
                                        tex
                                    }
                                    None => dems.flat(),
                                };
                                (
                                    Some(primary),
                                    Some(below_tex),
                                    Some(above_tex),
                                    &self.scratch.stack_shaders[stack],
                                    ColorMode::alpha_blended(),
                                )
                            }
                            StackRole::Standalone => (
                                drapes
                                    .texture(stack, &tile.id)
                                    .or_else(|| (stack == 0).then(|| (dems.flat(), [1.0, 0.0, 0.0, 0.0]))),
                                None,
                                None,
                                &self.scratch.stack_shaders[stack],
                                ColorMode::alpha_blended(),
                            ),
                        },
                        Set::Depth | Set::Ground | Set::Shadow => (
                            Some((dems.flat(), [1.0, 0.0, 0.0, 0.0])),
                            None,
                            None,
                            &surface_shader,
                            ColorMode::disabled(),
                        ),
                    };
                    let Some((drape, coords)) = drape else {
                        entry.set(None);
                        continue;
                    };
                    let drape = drape.clone();
                    let below_tex = below_tex.cloned();
                    let above_tex = above_tex.cloned();
                    drape_coords = coords;
                    let mesh = &meshes[surface_mesh];
                    let Some(draw) =
                        entry.get_or_insert_with(|| mesh_objects(context, shader, color_mode, mesh, cull_face_mode))
                    else {
                        continue;
                    };
                    if let Some(objects) = context.mesh_mut(draw) {
                        objects.set_shader_define(TERRAIN_SHADOWS, stack_shadow);
                        objects.set_shader_define(TERRAIN_LIGHTING, stack_lighting);
                        objects.set_texture(DRAPE_SLOT, Some(&drape));
                        objects.set_texture(SHADOW_MAP_SLOT, stack_shadow.then_some(shadow_map).flatten());
                        if let Some(tex) = below_tex.as_ref() {
                            objects.set_texture(DRAPE_BELOW_SLOT, Some(tex));
                        }
                        if let Some(tex) = above_tex.as_ref() {
                            objects.set_texture(DRAPE_ABOVE_SLOT, Some(tex));
                        }
                    }
                    draw
                };
                if let Some(objects) = context.mesh_mut(draw) {
                    objects.set_texture(GROUND_DEM_SLOT, Some(dem_texture));
                }
                // Nearest the center first: one draw of each tile.
                let frame_draw = Draw {
                    order: index as i64,
                    depth: Depth::Volume { mask: DepthMaskType::ReadWrite },
                    ..Draw::DEFAULT
                };
                let shadow_tile = stack_shadow.then_some(shadow_tile).flatten().unwrap_or_default();
                let drawable = TerrainDrawableUBO {
                    dem_coords,
                    drape_coords,
                    dem_scale,
                    shadow_flat: shadow_tile.flat,
                    shadow_globe: shadow_tile.globe,
                };
                if matches!(set, Set::Shadow) {
                    let bounds = ([0; 2], [mln_style::constants::EXTENT as i16; 2]);
                    if let Some(caster) =
                        shadow.and_then(|sun| sun.bounded_caster(&unwrapped, TileTransform::NONE, bounds))
                    {
                        draws.frame.push_caster_at(draw, tile.id, &caster, frame_draw, drawable);
                    }
                    continue;
                }
                tile_block.clear();
                if let Some(stack) = set.stack()
                    && let Some(shading) = stack_shadings[stack].as_deref()
                {
                    if matches!(self.scratch.stack_roles[stack], StackRole::Composite { .. }) {
                        shading.write_tile_block_with_neighbors(
                            &tile.id.canonical,
                            neighbor_below,
                            neighbor_above,
                            &mut tile_block,
                        );
                    } else {
                        shading.write_tile_block(&tile.id.canonical, &mut tile_block);
                    }
                }
                if tile_block.is_empty() {
                    draws.frame.push_at(draw, tile.id, &projection, frame_draw, drawable);
                } else if let Err(error) = draws.frame.push_at_raw(
                    draw,
                    tile.id,
                    &projection,
                    frame_draw,
                    &[bytemuck::bytes_of(&drawable), &tile_block],
                ) {
                    context.fail(format!("Pushing a custom terrain surface draw failed: {error}"));
                }
            }
        }
        let projection_transition = view.projection_transition() as f32;
        for (set, StackDraws { frame, .. }) in
            sets(&mut self.stacks, &mut self.depth, &mut self.ground, &mut self.shadow)
        {
            let surface_ubo = match set {
                Set::Stack(stack) => TerrainSurfaceUBO::for_frame(
                    &surface.props,
                    &ground_light,
                    lights.lighting_mix(stack),
                    projection_transition,
                    shadow,
                ),
                Set::Depth | Set::Ground | Set::Shadow => TerrainSurfaceUBO::new(&surface.props),
            };
            frame.block(&surface_ubo);
            if let Some((layout, bytes)) =
                set.stack().and_then(|stack| stack_shadings[stack].as_deref()).and_then(|s| s.uniform_block())
                && let Err(error) = frame.block_raw(layout, bytes)
            {
                context.fail(format!("Binding a custom terrain surface block failed: {error}"));
            }
            if matches!(set, Set::Shadow) {
                frame.project_cascades(shadow.is_some_and(FrameShadow::cascades));
            }
            frame.finish(gpu, context, None, None);
        }
        self.scratch.stack_shaders.clear();
        self.scratch.stack_shadings = recycle_empty(stack_shadings);
    }

    /// Drops offscreen cached terrain tile meshes and their cached bindings
    /// while preserving active tiles.
    pub(crate) fn clear_offscreen(&mut self) {
        for stack in self.stacks.iter_mut().chain(&mut self.depth).chain(&mut self.ground).chain(&mut self.shadow) {
            stack.tiles.clear_offscreen();
            stack.frame.sweep_bindings();
        }
    }

    /// Whether the backend failed to make the surface's shader the last
    /// time a frame asked for it, so that terrain draws nothing.
    pub(crate) fn failed(&self) -> bool {
        self.failed
    }

    /// The surface's shader and the ground depth's in `view`'s projection,
    /// made on `gpu` in `context` the first time; `None` where the backend
    /// failed to make either, logged when it starts failing. The context
    /// keeps what it made and what the backend refused
    /// ([`Context::shader`]), so asking again costs no build.
    pub(crate) fn shaders(
        &mut self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        view: &View,
        shadows: bool,
        lighting: bool,
    ) -> Option<[ShaderKey; 2]> {
        let variant = variant(view);
        let surface_shader = context.shader_key(&programs::TERRAIN, Uniforms::default(), variant);
        let depth_shader = context.shader_key(&programs::TERRAIN_DEPTH, Uniforms::default(), variant);
        let shaders = [surface_shader, depth_shader];
        let mut check = shaders.iter().try_for_each(|shader| context.shader(gpu, shader).map(|_| ()));
        if check.is_ok() && (shadows || lighting) {
            let mut active = shaders[0].clone();
            if shadows {
                active = active.with_define(TERRAIN_SHADOWS);
            }
            if lighting {
                active = active.with_define(TERRAIN_LIGHTING);
            }
            check = context.shader(gpu, &active).map(|_| ());
        }
        if check.is_err() {
            self.failed = true;
            return None;
        }
        self.failed = false;
        Some(shaders)
    }

    /// Uploads the meshes of the frame's draws.
    pub(crate) fn upload(&mut self, gpu: &mut dyn Gpu, context: &mut Context) {
        for StackDraws { frame, .. } in
            self.stacks.iter_mut().chain(&mut self.depth).chain(&mut self.ground).chain(&mut self.shadow)
        {
            frame.upload(gpu, context, None);
        }
    }

    /// Draws the frame's draws of `stack` into the open pass of `gpu`, the
    /// context's.
    pub(crate) fn render(&mut self, stack: usize, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>) {
        if let Some(StackDraws { frame, .. }) = self.stacks.get_mut(stack) {
            frame.render(gpu, parameters);
        }
    }

    pub(super) fn shadow_group(&self) -> Option<&Group> {
        self.shadow.as_ref().map(|stack| &stack.frame)
    }

    pub(super) fn shadow_group_mut(&mut self) -> Option<&mut Group> {
        self.shadow.as_mut().map(|stack| &mut stack.frame)
    }

    /// Whether the frame's draws draw the ground's depth.
    pub(crate) fn draws_ground(&self) -> bool {
        self.ground.is_some()
    }

    /// Draws the frame's draws of the surface's depth, if it made them, into
    /// the open pass of `gpu`, the context's: the frame's pass, before its
    /// layers.
    pub(crate) fn render_depth(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>) {
        if let Some(StackDraws { frame, .. }) = &mut self.depth {
            frame.render(gpu, parameters);
        }
    }

    /// Draws the frame's draws of the ground's depth, if it made them, into
    /// the open pass of `gpu`, the context's: the ground's pass.
    pub(crate) fn render_ground(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>) {
        if let Some(StackDraws { frame, .. }) = &mut self.ground {
            frame.render(gpu, parameters);
        }
    }
}

/// How each stack participates in terrain surface drawing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StackRole {
    /// Drawn as its own terrain surface pass.
    Standalone,
    /// Custom-shaded stack whose shader accepts optional adjacent plain drapes
    /// in slots 3 (`drape_below`) and 4 (`drape_above`), absorbing their
    /// passes.
    Composite { below: Option<usize>, above: Option<usize> },
    /// Absorbed into an adjacent [`StackRole::Composite`] pass; emits no draws.
    Absorbed,
}

/// Assigns each stack a [`StackRole`], merging adjacent plain stacks (below
/// and/or above) in the same draped run and with the same `lighting_mix` into
/// any custom-shaded stack whose [`SurfaceShading::composites_neighbors`] is
/// true.
fn stack_roles(
    stack_shadings: &[Option<&mut dyn super::SurfaceShading>],
    lights: &DrapeStacks,
    roles: &mut Vec<StackRole>,
) {
    let stacks = stack_shadings.len();
    roles.clear();
    roles.resize(stacks, StackRole::Standalone);
    for s in 0..stacks {
        if !stack_shadings[s].as_deref().is_some_and(super::SurfaceShading::composites_neighbors) {
            continue;
        }
        let mix_bits = lights.lighting_mix(s).to_bits();
        let can_absorb = |other: usize, roles: &[StackRole]| {
            matches!(roles[other], StackRole::Standalone)
                && stack_shadings[other].is_none()
                && !lights.lights_before_blending(other)
                && lights.same_run(s, other)
                && lights.lighting_mix(other).to_bits() == mix_bits
        };
        let below = if s > 0 && can_absorb(s - 1, roles) {
            roles[s - 1] = StackRole::Absorbed;
            Some(s - 1)
        } else {
            None
        };
        let above = if s + 1 < stacks && can_absorb(s + 1, roles) {
            roles[s + 1] = StackRole::Absorbed;
            Some(s + 1)
        } else {
            None
        };
        roles[s] = StackRole::Composite { below, above };
    }
}

/// A set of the terrain's draws.
#[derive(Clone, Copy)]
enum Set {
    /// A stack of draped layers' surface.
    Stack(usize),
    /// The surface's depth, in the frame's pass.
    Depth,
    /// The ground's depth, in its own pass.
    Ground,
    /// The surface without skirts in the shadow atlas.
    Shadow,
}

impl Set {
    /// The stack, for a stack's set.
    fn stack(self) -> Option<usize> {
        match self {
            Set::Stack(stack) => Some(stack),
            Set::Depth | Set::Ground | Set::Shadow => None,
        }
    }
}

/// The stacks followed by the requested depth, ground, and shadow passes.
fn sets<'a>(
    stacks: &'a mut [StackDraws],
    depth: &'a mut Option<StackDraws>,
    ground: &'a mut Option<StackDraws>,
    shadow: &'a mut Option<StackDraws>,
) -> impl Iterator<Item = (Set, &'a mut StackDraws)> {
    let stacks = stacks.iter_mut().enumerate().map(|(stack, draws)| (Set::Stack(stack), draws));
    stacks
        .chain(depth.iter_mut().map(|draws| (Set::Depth, draws)))
        .chain(ground.iter_mut().map(|draws| (Set::Ground, draws)))
        .chain(shadow.iter_mut().map(|draws| (Set::Shadow, draws)))
}

/// Reciprocal horizontal meters per DEM texel along the grid axes at the
/// tile's north and south edges: `[inv_mx_n, inv_my_n, inv_mx_s, inv_my_s]`.
fn dem_texel_scale(tile: CanonicalTileID, dem_z: u8, dim: u32, world: &mln_style::crs::WorldMapping) -> [f32; 4] {
    let tiles = 2f64.powi(i32::from(tile.z));
    let x = (f64::from(tile.x) + 0.5) / tiles;
    let y_n = f64::from(tile.y) / tiles;
    let y_s = (f64::from(tile.y) + 1.0) / tiles;
    let y_c = (f64::from(tile.y) + 0.5) / tiles;
    let mut frames = [LocalGroundFrame::Unavailable; 3];
    world.local_ground_frames(&[[x, y_n], [x, y_s], [x, y_c]], &mut frames);
    let dem_texels_per_world = f64::from(dim) * 2f64.powi(i32::from(dem_z));
    let inv_m = |frame: LocalGroundFrame| -> Option<[f32; 2]> {
        let scale = frame.metric_frame()?.grid_units_per_meter()?.map(|s| (s * dem_texels_per_world) as f32);
        scale.iter().all(|s| s.is_finite()).then_some(scale)
    };
    let center = inv_m(frames[2]).unwrap_or([0.0, 0.0]);
    let north = inv_m(frames[0]).unwrap_or(center);
    let south = inv_m(frames[1]).unwrap_or(center);
    [north[0], north[1], south[0], south[1]]
}

/// The variant of the surface's shader in `view`: the globe's while it
/// draws the globe, through its handover to Mercator too.
fn variant(view: &View) -> ProjectionVariant {
    if view.is_globe() { ProjectionVariant::Globe } else { ProjectionVariant::Mercator }
}

/// Whether the grid of `tile` in `view` closes the north and the south
/// pole: on the globe, for a tile of the first or the last row.
fn poles(view: &View, tile: CanonicalTileID) -> [bool; 2] {
    let last = (1u32 << tile.z) - 1;
    [view.is_globe() && tile.y == 0, view.is_globe() && tile.y == last]
}

/// The index in `meshes` of the grid with `skirts` and the caps of `poles`,
/// made in the stores of `context` the first time.
fn mesh(meshes: &mut Vec<SharedMesh>, context: &mut Context, skirts: bool, poles: [bool; 2]) -> usize {
    if let Some(index) = meshes.iter().position(|mesh| mesh.skirts == skirts && mesh.poles == poles) {
        return index;
    }
    let TerrainMesh { vertices, indices } = TerrainMesh::new(skirts, poles);
    meshes.push(SharedMesh {
        skirts,
        poles,
        vertex_count: vertices.len(),
        vertices: context.add_vertices(vertices),
        index_count: indices.len(),
        indexes: context.add_indexes(Indexes::new(indices)),
    });
    meshes.len() - 1
}

/// The mesh of a tile's draw of the grid `mesh` with `shader`, in
/// `color_mode`, culling as `cull_face_mode` says.
fn mesh_objects(
    context: &mut Context,
    shader: &ShaderKey,
    color_mode: ColorMode,
    mesh: &SharedMesh,
    cull_face_mode: CullFaceMode,
) -> Mesh {
    let mut vertices = VertexAttributeArray::new();
    vertices.set_shared(
        "pos",
        SharedAttribute::new(mesh.vertices.clone(), AttributeDataType::Short4, 0, size_of::<TerrainVertex>() as u32),
    );
    let geometry = DrawGeometry {
        vertices,
        vertex_count: mesh.vertex_count,
        mode: DrawMode::Triangles(),
        indexes: mesh.indexes.clone().into(),
        ranges: vec![DrawRange::indexes(mesh.index_count)],
        instances: None,
    };
    Mesh::new(context, shader.clone(), color_mode, cull_face_mode, geometry, Textures::default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::terrain::Draped;

    struct CompositeShading;

    impl super::super::SurfaceShading for CompositeShading {
        fn program(&self) -> &'static Program {
            &programs::TERRAIN
        }

        fn composites_neighbors(&self) -> bool {
            true
        }
    }

    #[test]
    fn stack_roles_absorbs_both_below_and_above_plain_stacks_in_same_run() {
        let stacks = DrapeStacks::of([
            (0, Some(Draped::Plain(0.0))),
            (1, Some(Draped::Lit(0.0))),
            (2, Some(Draped::Plain(0.0))),
        ]);
        let mut shading = CompositeShading;
        let shadings: [Option<&mut dyn super::super::SurfaceShading>; 3] = [None, Some(&mut shading), None];
        let mut roles = Vec::new();
        stack_roles(&shadings, &stacks, &mut roles);
        assert_eq!(
            roles.as_slice(),
            &[StackRole::Absorbed, StackRole::Composite { below: Some(0), above: Some(2) }, StackRole::Absorbed]
        );
    }

    #[test]
    fn stack_roles_skips_mixed_blend_and_different_run_or_lighting_mix() {
        let stacks = DrapeStacks::of([
            (0, Some(Draped::Plain(1.0))),
            (1, Some(Draped::Blends(0.0))),
            (2, Some(Draped::Lit(0.0))),
            (3, Some(Draped::Plain(0.5))),
            (4, None),
            (5, Some(Draped::Lit(0.0))),
            (6, Some(Draped::Plain(0.0))),
        ]);
        let mut s1 = CompositeShading;
        let mut s2 = CompositeShading;
        let shadings: [Option<&mut dyn super::super::SurfaceShading>; 5] =
            [None, Some(&mut s1), None, Some(&mut s2), None];
        let mut roles = Vec::new();
        stack_roles(&shadings, &stacks, &mut roles);
        // Stack 0 lights_before_blending, stack 2 has different lighting_mix,
        // stack 3 is in a different run from stack 2, and stack 4 matches stack 3.
        assert_eq!(
            roles.as_slice(),
            &[
                StackRole::Standalone,
                StackRole::Composite { below: None, above: None },
                StackRole::Standalone,
                StackRole::Composite { below: None, above: Some(4) },
                StackRole::Absorbed,
            ]
        );
    }
}
