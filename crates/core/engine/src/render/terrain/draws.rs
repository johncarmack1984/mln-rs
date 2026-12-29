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
use crate::layer::layer_drawing::TileMap;
use crate::log_target;
use crate::render::light::GroundLight;
use crate::render::paint_parameters::PaintParameters;
use crate::render::shadow::{FrameShadow, SHADOWS_DEFINE};
use crate::render::terrain::programs;
use crate::render::terrain::ubo::{TerrainDrawableUBO, TerrainSurfaceUBO};

/// The slots of the programs' textures that the draws bind.
const SHADOW_MAP_SLOT: TextureSlot = programs::TERRAIN.texture_slot("shadow_map");
const GROUND_DEM_SLOT: TextureSlot = programs::TERRAIN.texture_slot("ground_dem");
const DRAPE_SLOT: TextureSlot = programs::TERRAIN.texture_slot("drape");
const TERRAIN_SHADOWS: Define = programs::TERRAIN.define(SHADOWS_DEFINE);
const TERRAIN_LIGHTING: Define = programs::TERRAIN.define(programs::LIGHTING_DEFINE);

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
        for (set, wanted) in
            [(&mut self.depth, depth_first), (&mut self.ground, ground), (&mut self.shadow, shadow.is_some())]
        {
            if !wanted {
                *set = None;
            } else if set.is_none() {
                *set = Some(StackDraws::default());
            }
        }
        for stack in self.stacks.iter_mut().chain(&mut self.depth).chain(&mut self.ground).chain(&mut self.shadow) {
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
                let Some(entry) = draws.tiles.entry(&tile.id) else {
                    continue;
                };
                // Where a stack draws nothing in the tile, it has no drape
                // and no draw, but the first stack's draw writes the depth
                // the stacks above test, so it draws transparent there. The
                // surface depth's draws write depth only.
                let mut drape_coords = [1.0, 0.0, 0.0, 0.0];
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
                    let mesh = || mesh_objects(context, &depth_shader, color, mesh, cull);
                    entry.value.get_or_insert_with(mesh)
                } else {
                    let (drape, shader, color_mode) = match set {
                        Set::Stack(stack) => (
                            drapes
                                .texture(stack, &tile.id)
                                .or_else(|| (stack == 0).then(|| (dems.flat(), [1.0, 0.0, 0.0, 0.0]))),
                            &stack_shaders[stack],
                            ColorMode::alpha_blended(),
                        ),
                        Set::Depth | Set::Ground | Set::Shadow => {
                            (Some((dems.flat(), [1.0, 0.0, 0.0, 0.0])), &surface_shader, ColorMode::disabled())
                        }
                    };
                    let Some((drape, coords)) = drape else {
                        *entry.value = None;
                        continue;
                    };
                    let drape = drape.clone();
                    drape_coords = coords;
                    let mesh = &meshes[surface_mesh];
                    let mesh = || mesh_objects(context, shader, color_mode, mesh, cull_face_mode);
                    let draw = entry.value.get_or_insert_with(mesh);
                    if let Some(objects) = context.mesh_mut(draw) {
                        objects.set_shader_define(TERRAIN_SHADOWS, stack_shadow);
                        objects.set_shader_define(TERRAIN_LIGHTING, stack_lighting);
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
