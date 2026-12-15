//! The terrain's draws: one per terrain tile and stack of draped layers, of
//! the shared grids, each with the tile's projection, where it reads its
//! DEM and its drape's light in entries of its stack's storage buffers,
//! raised by the DEM's texture and sampling the tile's drape of the stack,
//! which they shade with the stack's light, if it has one, and cover with
//! the frame's fog; one per terrain tile of the surface's depth, where 3D
//! layers draw before the surface; and one per terrain tile of the ground's
//! depth into its texture, where layers hide behind the ground.

use mln_gfx::color_mode::ColorMode;
use mln_gfx::cull_face_mode::CullFaceMode;
use mln_gfx::gpu::{Gpu, ShaderKey};
use mln_gfx::projection_variant::ProjectionVariant;
use mln_gfx::shaders::bindings::TextureSlot;
use mln_gfx::shaders::program::{Define, Program};
use mln_gfx::{AttributeDataType, DepthMaskType, DrawMode};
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
use crate::layer::layer_drawing::TileMap;
use crate::log_target;
use crate::render::paint_parameters::PaintParameters;
use crate::render::shadow::SHADOWS_DEFINE;
use crate::render::terrain::programs;
use crate::render::terrain::ubo::{TerrainDrawableUBO, TerrainFog, TerrainSurfaceUBO};

/// The slots of the programs' textures that the draws bind.
const SHADOW_MAP_SLOT: TextureSlot = programs::TERRAIN.texture_slot("shadow_map");
const GROUND_DEM_SLOT: TextureSlot = programs::TERRAIN.texture_slot("ground_dem");
const DRAPE_SLOT: TextureSlot = programs::TERRAIN.texture_slot("drape");
const TERRAIN_SHADOWS: Define = programs::TERRAIN.define(SHADOWS_DEFINE);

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
    /// The mesh of each tile's draw.
    tiles: TileMap<Mesh>,
    /// The frame's draws of them.
    frame: Group,
}

/// How the draws and grids were made: the projection variant and whether their
/// grids have skirts.
type BuiltFor = (ProjectionVariant, bool);

/// The draws of the terrain's tiles, a set for each stack, which draw in the
/// translucent pass, a set of the surface's depth and one of the ground's
/// depth, where the frame draws them, nearest the center first,
/// testing and writing the 3D depth range. The sets share the grids, the
/// DEM textures and each tile's projection and DEM coordinates.
#[derive(Default)]
pub(crate) struct TerrainDraws {
    /// The draws of each of the frame's stacks.
    stacks: Vec<StackDraws>,
    /// The draws of the surface's depth, transparent, which draw before the
    /// frame's layers ([`TerrainDraws::render_depth`]): the same draws as
    /// the stacks', so the same depth.
    depth: Option<StackDraws>,
    /// The draws of the ground's depth into its texture
    /// ([`TerrainDraws::render_ground`]).
    ground: Option<StackDraws>,
    /// The grids the draws hold: on the globe, the tiles of the first and
    /// last rows draw grids with caps to the poles.
    meshes: Vec<SharedMesh>,
    /// How the draws and the grids were made.
    built_for: Option<BuiltFor>,
    /// Whether the backend failed to make the surface's shader the last
    /// time a frame asked for it.
    failed: bool,
}

impl TerrainDraws {
    /// Makes the frame's draws of the tiles of `cover`, one for each of the
    /// stacks of `drapes`, which read the DEM textures of `dems`, sample the
    /// tile's drape of their stack, shade it with the stack's light of
    /// `stacks` if it has one, cover it with `fog`, and draw as `surface`
    /// says, and, if `depth_first`, one of the surface's depth, and, if
    /// `ground`, one of the ground's depth; or drops the draws and what they
    /// share for `None`, a frame without terrain, or where there is nothing
    /// to draw. Each tile projects as the frame's view does, onto the globe
    /// on a globe.
    pub(crate) fn update(
        &mut self,
        gpu: &mut dyn Gpu,
        parameters: &mut PaintParameters<'_>,
        cover: Option<(&TerrainCover, &DemBindings)>,
        (surface, fog): (Surface, TerrainFog),
        (drapes, lights, layers): (&Drapes, &DrapeStacks, &mut [Box<dyn crate::layer::render_layer::RenderLayer>]),
        (depth_first, ground): (bool, bool),
    ) {
        let stacks = drapes.stacks();
        let draws = stacks > 0 || ground;
        let has_shadows = parameters.shadow.as_deref().is_some_and(|shadow| shadow.params().ground_darkening > 1e-5);
        let shaders =
            cover.filter(|_| draws).and_then(|_| self.shaders(gpu, parameters.context, parameters.view(), has_shadows));
        let (Some((cover, dems)), Some([surface_shader, depth_shader])) = (cover, shaders) else {
            self.stacks.clear();
            self.depth = None;
            self.ground = None;
            self.meshes.clear();
            self.built_for = None;
            return;
        };

        let mut stack_shadings: smallvec::SmallVec<[Option<&mut dyn super::SurfaceShading>; 4]> =
            (0..stacks).map(|_| None).collect();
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
        let shadow = parameters.shadow.as_deref().filter(|_| has_shadows);
        let context = &mut *parameters.context;
        let proj_variant = variant(view);
        let built_for = (proj_variant, surface.skirts);
        if self.built_for != Some(built_for) {
            // The draws hold the other variant's shader or the other grids.
            self.stacks.clear();
            self.depth = None;
            self.ground = None;
            self.meshes.clear();
            self.built_for = Some(built_for);
        }

        let remap_clip_z = needs_depth_remap(view, context.caps().clip_depth);
        self.stacks.resize_with(stacks, StackDraws::default);
        let cover_ids: smallvec::SmallVec<[CanonicalTileID; 32]> =
            cover.tiles.iter().map(|tile| tile.id.canonical).collect();
        let mut stack_shaders: smallvec::SmallVec<[ShaderKey; 4]> = smallvec::SmallVec::with_capacity(stacks);
        for (stack_idx, stack) in self.stacks.iter_mut().enumerate() {
            let program = match &mut stack_shadings[stack_idx] {
                Some(shading) => {
                    shading.set_tiles(&cover_ids, view.world());
                    shading.program()
                }
                None => &programs::TERRAIN,
            };
            if stack.program != Some(program) {
                stack.tiles.clear();
                stack.program = Some(program);
            }
            let key = if std::ptr::eq(program, &raw const programs::TERRAIN) {
                surface_shader.clone()
            } else {
                context.shader_key(program, Uniforms::default(), proj_variant)
            };
            stack_shaders.push(key);
        }
        for (set, wanted) in [(&mut self.depth, depth_first), (&mut self.ground, ground)] {
            if !wanted {
                *set = None;
            } else if set.is_none() {
                *set = Some(StackDraws::default());
            }
        }
        for stack in self.stacks.iter_mut().chain(&mut self.depth).chain(&mut self.ground) {
            stack.tiles.set_tiles(cover.tiles.iter().map(|tile| tile.id));
        }
        let mut tile_block = Vec::new();
        for (index, tile) in cover.tiles.iter().enumerate() {
            let bound = tile.dem.and_then(|(id, coords)| Some((dems.dem(&id)?, coords)));
            let (dem_texture, dem_coords) = match bound {
                Some(((texture, dim), coords)) => {
                    (texture, [coords.scale, coords.offset[0], coords.offset[1], dim as f32])
                }
                None => (dems.flat(), [0.0; 4]),
            };
            let unwrapped = tile.id.to_unwrapped();
            let projection = view.projection_data_with(&unwrapped, proj_matrix).ubo_with_depth(0.0, remap_clip_z);
            let shadow_tile = shadow.map(|shadow| shadow.tile_receiver(&unwrapped, TileTransform::NONE));
            let shadow_map = shadow.map(super::super::shadow::pass::FrameShadow::map);
            // The ground's depth is the surface's without the skirts, which
            // fill the cracks between tiles: a skirt that the camera sees
            // edge-on draws the depth of no ground, as a rasterizer makes it.
            let poles = poles(view, tile.id.canonical);
            let surface_mesh = mesh(&mut self.meshes, context, surface.skirts, poles);
            let ground_mesh = self.ground.is_some().then(|| mesh(&mut self.meshes, context, false, poles));
            let meshes = &self.meshes;
            for (set, draws) in sets(&mut self.stacks, &mut self.depth, &mut self.ground) {
                let Some(entry) = draws.tiles.entry(&tile.id) else {
                    continue;
                };
                // Where a stack draws nothing in the tile, it has no drape
                // and no draw, but the first stack's draw writes the depth
                // the stacks above test, so it draws transparent there. The
                // surface depth's draws draw so everywhere.
                let mut drape_coords = [1.0, 0.0, 0.0, 0.0];
                let stack_shadow = matches!(set, Set::Stack(_)) && has_shadows;
                let draw = if matches!(set, Set::Ground) {
                    let Some(mesh) = ground_mesh.map(|index| &meshes[index]) else {
                        continue;
                    };
                    let mesh = || mesh_objects(context, &depth_shader, ColorMode::unblended(), mesh, cull_face_mode);
                    entry.value.get_or_insert_with(mesh)
                } else {
                    let (drape, shader) = match set {
                        Set::Stack(stack) => (
                            drapes
                                .texture(stack, &tile.id)
                                .or_else(|| (stack == 0).then(|| (dems.flat(), [1.0, 0.0, 0.0, 0.0]))),
                            &stack_shaders[stack],
                        ),
                        Set::Depth | Set::Ground => (Some((dems.flat(), [1.0, 0.0, 0.0, 0.0])), &surface_shader),
                    };
                    let Some((drape, coords)) = drape else {
                        *entry.value = None;
                        continue;
                    };
                    let drape = drape.clone();
                    drape_coords = coords;
                    let mesh = &meshes[surface_mesh];
                    let mesh = || mesh_objects(context, shader, ColorMode::alpha_blended(), mesh, cull_face_mode);
                    let draw = entry.value.get_or_insert_with(mesh);
                    if let Some(objects) = context.mesh_mut(draw) {
                        objects.set_shader_define(TERRAIN_SHADOWS, stack_shadow);
                        objects.set_texture(DRAPE_SLOT, Some(&drape));
                        objects.set_texture(SHADOW_MAP_SLOT, stack_shadow.then_some(shadow_map).flatten());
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
                    shadow_flat: shadow_tile.flat,
                    shadow_globe: shadow_tile.globe,
                };
                tile_block.clear();
                if let Some(shading) = set.stack().and_then(|stack| stack_shadings[stack].as_deref()) {
                    shading.write_tile_block(&tile.id.canonical, &mut tile_block);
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
        let surface_ubo = match shadow {
            Some(shadow) => {
                let p = shadow.params();
                TerrainSurfaceUBO::with_shadow(
                    &surface.props,
                    &fog,
                    [p.ground_darkening, p.depth_bias, 0.0, 0.0],
                    shadow.frame_receiver(),
                )
            }
            None => TerrainSurfaceUBO::new(&surface.props, &fog),
        };
        for (set, StackDraws { frame, .. }) in sets(&mut self.stacks, &mut self.depth, &mut self.ground) {
            frame.block(&surface_ubo);
            if let Some((layout, bytes)) =
                set.stack().and_then(|stack| stack_shadings[stack].as_deref()).and_then(|s| s.uniform_block())
                && let Err(error) = frame.block_raw(layout, bytes)
            {
                context.fail(format!("Binding a custom terrain surface block failed: {error}"));
            }
            frame.finish(gpu, context, None, []);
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
    ) -> Option<[ShaderKey; 2]> {
        let variant = variant(view);
        let surface_shader = context.shader_key(&programs::TERRAIN, Uniforms::default(), variant);
        let depth_shader = context.shader_key(&programs::TERRAIN_DEPTH, Uniforms::default(), variant);
        let shaders = [surface_shader, depth_shader];
        let mut check = shaders.iter().try_for_each(|shader| context.shader(gpu, shader).map(|_| ()));
        if check.is_ok() && shadows {
            let shadow_shader = shaders[0].clone().with_define(TERRAIN_SHADOWS);
            check = context.shader(gpu, &shadow_shader).map(|_| ());
        }
        if let Err(error) = check {
            if !self.failed {
                tracing::warn!(target: log_target::RENDER, error = %error, "Terrain draws nothing on this backend");
            }
            self.failed = true;
            return None;
        }
        self.failed = false;
        Some(shaders)
    }

    /// Uploads the meshes of the frame's draws.
    pub(crate) fn upload(&mut self, gpu: &mut dyn Gpu, context: &mut Context) {
        for StackDraws { frame, .. } in self.stacks.iter_mut().chain(&mut self.depth).chain(&mut self.ground) {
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

/// A set of the terrain's draws.
#[derive(Clone, Copy)]
enum Set {
    /// A stack of draped layers' surface.
    Stack(usize),
    /// The surface's depth, in the frame's pass.
    Depth,
    /// The ground's depth, in its own pass.
    Ground,
}

impl Set {
    /// The stack, for a stack's set.
    fn stack(self) -> Option<usize> {
        match self {
            Set::Stack(stack) => Some(stack),
            Set::Depth | Set::Ground => None,
        }
    }
}

/// The sets of draws: each of `stacks`, then `depth` and `ground` where the
/// frame has them.
fn sets<'a>(
    stacks: &'a mut [StackDraws],
    depth: &'a mut Option<StackDraws>,
    ground: &'a mut Option<StackDraws>,
) -> impl Iterator<Item = (Set, &'a mut StackDraws)> {
    let stacks = stacks.iter_mut().enumerate().map(|(stack, draws)| (Set::Stack(stack), draws));
    stacks
        .chain(depth.iter_mut().map(|draws| (Set::Depth, draws)))
        .chain(ground.iter_mut().map(|draws| (Set::Ground, draws)))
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
