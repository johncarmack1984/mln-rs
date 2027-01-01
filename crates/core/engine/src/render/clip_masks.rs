use glam::{Mat4, Vec3};
use mln_gfx::gpu::{
    BindGroupEntry, BindingsDesc, BindingsId, BufferSlice, BufferUsage, CompileJob, DepthState, Draw, DynamicState,
    FixedState, GeometryDesc, GeometryId, Gpu, GpuError, PipelineId, PipelineKey, ShaderId, ShaderKey,
    StencilClearMethod, StencilState, TargetFormats, VertexAttribute, VertexBufferBinding, VertexBufferLayout,
    VertexStep,
};
use mln_gfx::projection_variant::ProjectionVariant;
use mln_gfx::shaders::bindings::{BlockBinding, PROJECTION_ID};
use mln_gfx::shaders::layer_ubo::ProjectionUBO;
use mln_gfx::stencil_mode::Test;
use mln_gfx::types::StencilOpType;
use mln_gfx::{AttributeDataType, ColorMode, CullFaceMode, DepthMode, DrawModeType, StencilMode};
use mln_style::collections::VecMap;
use mln_style::constants::EXTENT;
use mln_style::subdivision_granularity::SubdivisionGranularitySetting;

use crate::draw::buffer::Buffer;
use crate::draw::context::Context;
use crate::draw::objects::Entries;
use crate::draw::owned::Owned;
use crate::draw::vertex_attribute::Uniforms;
use crate::render::globe::tile_mesh::tile_mesh;
use crate::render::paint_parameters::DrawTarget;
use crate::render::static_data::RenderStaticData;
use crate::shaders::programs;
use crate::tile::UnwrappedTileID;

/// The vertex layout of the masks' meshes: a tile position of two shorts.
fn layout() -> VertexBufferLayout {
    VertexBufferLayout {
        stride: 4,
        step: VertexStep::Vertex,
        attributes: vec![VertexAttribute {
            location: const { programs::CLIPPING_MASK.location("pos") as u32 },
            format: AttributeDataType::Short2,
            offset: 0,
        }],
    }
}

/// What a mask's mesh is of: on the globe the zoom, whether the tile is on
/// the top or the bottom row (with a pole cap) and whether it has a border;
/// elsewhere [`SQUARE`].
type MeshKey = (u8, bool, bool, bool);

/// The key of the square, which every mask off the globe draws.
const SQUARE: MeshKey = (0, false, false, false);

/// A mesh that masks draw, and its geometry, made at its first draw.
struct Mesh {
    vertices: Buffer,
    indices: Buffer,
    index_count: u32,
    geometry: Option<Owned<GeometryId>>,
}

impl Mesh {
    fn new(gpu: &mut dyn Gpu, context: &mut Context, vertices: &[[i16; 2]], indices: &[u16]) -> Option<Mesh> {
        let device = context.device();
        let index_count = indices.len() as u32;
        let made = device.buffer(gpu, BufferUsage::Vertex, bytemuck::cast_slice(vertices)).and_then(|vertices| {
            Ok((vertices, device.buffer(gpu, BufferUsage::Index, bytemuck::cast_slice(indices))?))
        });
        match made {
            Ok((vertices, indices)) => Some(Mesh { vertices, indices, index_count, geometry: None }),
            Err(error) => {
                context.fail(format!("Making a clipping mask's mesh failed: {error}"));
                None
            }
        }
    }

    fn geometry(&mut self, gpu: &mut dyn Gpu, context: &Context, shader: ShaderId) -> Result<GeometryId, GpuError> {
        if let Some(geometry) = &self.geometry {
            return Ok(geometry.id());
        }
        let geometry = gpu.create_geometry(&GeometryDesc {
            shader,
            vertex_buffers: &[VertexBufferBinding {
                layout: &layout(),
                slice: BufferSlice { buffer: self.vertices.id(), offset: 0 },
            }],
            index_buffer: self.indices.id(),
        })?;
        self.geometry = Some(context.own(geometry, Vec::new()));
        Ok(geometry)
    }
}

/// What clears the stencil by drawing ([`StencilClearMethod::Draw`]): the
/// square of a Mercator mask, which its projection stretches over the whole
/// of clip space, so that it covers the target whatever the frame's
/// projection, and every mask drawn into it.
struct Clear {
    /// The Mercator clipping mask shader.
    shader: ShaderKey,
    mesh: Mesh,
    /// The projection that takes the square to clip space's.
    projection: Buffer,
    /// The bindings of `projection`, and the epoch of the global buffers
    /// they were made at.
    bindings: Option<(u64, Owned<BindingsId>)>,
}

impl Clear {
    fn new(gpu: &mut dyn Gpu, context: &mut Context) -> Option<Clear> {
        let shader = context.shader_key(&programs::CLIPPING_MASK, Uniforms::default(), ProjectionVariant::Mercator);
        let mesh =
            Mesh::new(gpu, context, &RenderStaticData::tile_vertices(), &RenderStaticData::quad_triangle_indices())?;
        // From the square's corners, 0 and `EXTENT`, to clip space's, -1 and 1.
        let scale = 2.0 / EXTENT as f32;
        let matrix =
            Mat4::from_translation(Vec3::new(-1.0, -1.0, 0.0)) * Mat4::from_scale(Vec3::new(scale, scale, 1.0));
        let ubo = ProjectionUBO { matrix: matrix.to_cols_array(), ..ProjectionUBO::default() };
        let mut projection = None;
        context.device().write_uniforms(gpu, &mut projection, bytemuck::bytes_of(&ubo), true);
        Some(Clear { shader, mesh, projection: projection?, bindings: None })
    }
}

/// The tile clipping masks: for each tile that the frame's draw groups can
/// clip to, a mesh of the clipping mask shader that writes a stencil value
/// over the tile and nothing else.
#[derive(Default)]
pub(crate) struct ClipMasks {
    /// Whether the masks are the globe's.
    globe: bool,
    shader: Option<ShaderKey>,
    shader_id: Option<ShaderId>,
    /// The meshes of the masks.
    meshes: VecMap<MeshKey, Mesh>,
    /// Each tile's slot of `projections` and the keys of its meshes: on the
    /// globe with a border and then without, elsewhere the square twice.
    masks: VecMap<UnwrappedTileID, (usize, [MeshKey; 2])>,
    /// The masks' projections, packed in tile order as a storage buffer.
    projections: Option<Buffer>,
    /// The bytes currently uploaded to `projections`.
    uploaded: Vec<u8>,
    /// Failure epoch that `uploaded` is valid for.
    write_failure_epoch: u64,
    /// Scratch buffer assembled during [`update`](Self::update) to skip writes
    /// when projection bytes are unchanged.
    bytes: Vec<u8>,
    /// The bindings of `projections` and the global buffers, paired with the
    /// global buffers' epoch when they were made.
    bindings: Option<(u64, Owned<BindingsId>)>,
    pipelines: Vec<(TargetFormats, PipelineId)>,
    /// What clears the stencil, where the backend clears it by drawing.
    clear: Option<Clear>,
}

impl ClipMasks {
    /// Makes and uploads the masks of `tiles`, sorted and without repeats,
    /// that `projection` projects, and drops the others. Each mask is drawn
    /// over the area that `projection` gives its tile.
    pub(crate) fn update(
        &mut self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        globe: bool,
        tiles: &[UnwrappedTileID],
        projection: impl Fn(&UnwrappedTileID) -> ProjectionUBO,
    ) {
        if globe != self.globe {
            *self = ClipMasks { globe, clear: self.clear.take(), ..ClipMasks::default() };
        }
        if self.clear.is_none() && context.caps().stencil_clear() == StencilClearMethod::Draw {
            self.clear = Clear::new(gpu, context);
        }
        self.shader.get_or_insert_with(|| {
            let variant = if globe { ProjectionVariant::Globe } else { ProjectionVariant::Mercator };
            context.shader_key(&programs::CLIPPING_MASK, Uniforms::default(), variant)
        });
        if tiles.is_empty() {
            self.masks.clear();
            self.meshes.clear();
            self.projections = None;
            self.uploaded.clear();
            self.bindings = None;
            return;
        }
        let size = size_of::<ProjectionUBO>();
        self.bytes.clear();
        self.bytes.reserve(tiles.len() * size);
        let tiles_before = self.masks.len();
        self.masks.retain(|tile, _| tiles.binary_search(tile).is_ok());
        let tiles_gone = self.masks.len() < tiles_before;
        for (slot, tile) in tiles.iter().enumerate() {
            self.bytes.extend_from_slice(bytemuck::bytes_of(&projection(tile)));
            if let Some((kept, _)) = self.masks.get_mut(tile) {
                *kept = slot;
                continue;
            }
            let keys = if globe {
                let canonical = &tile.canonical;
                [true, false]
                    .map(|borders| (canonical.z, canonical.y == 0, canonical.y == (1u32 << canonical.z) - 1, borders))
            } else {
                [SQUARE; 2]
            };
            for key in keys {
                if self.meshes.contains_key(&key) {
                    continue;
                }
                let mesh = if globe {
                    let (_, _, _, borders) = key;
                    let mesh = tile_mesh(&tile.canonical, borders, SubdivisionGranularitySetting::globe().stencil);
                    Mesh::new(gpu, context, &mesh.vertices, mesh.triangles.as_flattened())
                } else {
                    let indices = RenderStaticData::quad_triangle_indices();
                    Mesh::new(gpu, context, &RenderStaticData::tile_vertices(), &indices)
                };
                if let Some(mesh) = mesh {
                    self.meshes.insert(key, mesh);
                }
            }
            self.masks.insert(*tile, (slot, keys));
        }
        // Those of the tiles gone go with them.
        if tiles_gone {
            let masks = &self.masks;
            self.meshes.retain(|key, _| masks.values().any(|(_, keys)| keys.contains(key)));
        }
        let device = context.device();
        let failure_epoch = device.write_failure_epoch();
        if self.write_failure_epoch != failure_epoch {
            self.uploaded.clear();
            self.write_failure_epoch = failure_epoch;
        }
        if self.projections.is_none() || self.bytes != self.uploaded {
            if device.write_uniforms(gpu, &mut self.projections, &self.bytes, true) {
                self.bindings = None;
            }
            if !device.failed() && self.projections.is_some() {
                std::mem::swap(&mut self.uploaded, &mut self.bytes);
            } else {
                self.uploaded.clear();
            }
        }
    }

    /// Draws the mask of each tile of `masks` with its stencil value, which
    /// it writes over the tile whatever the stencil buffer holds there.
    /// Every tile must be one `update` made a mask for.
    pub(crate) fn draw(
        &mut self,
        gpu: &mut dyn Gpu,
        masks: &[(UnwrappedTileID, u8)],
        target: DrawTarget,
        context: &mut Context,
    ) {
        if let Err(error) = self.draw_in(gpu, masks, target, context) {
            context.fail(format!("Drawing the clipping masks failed: {error}"));
        }
    }

    /// Starts compiling, through `gpu`, the pipeline of the masks of the
    /// frame's tiles in a pass into `targets`, where the frame has masks to
    /// draw, as [`Context::prepare_pipeline`] does: their draw takes what
    /// the compile made. Makes their shader.
    pub(crate) fn prepare_pipeline(
        &mut self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        targets: TargetFormats,
        spawn: &mut dyn FnMut(CompileJob),
    ) {
        let Some(shader) = self.shader.as_ref().filter(|_| !self.masks.is_empty()) else {
            return;
        };
        if self.pipelines.iter().any(|(cached, _)| *cached == targets) {
            return;
        }
        let shader_id = match self.shader_id {
            Some(id) => id,
            None => match context.shader(gpu, shader) {
                Ok(id) => *self.shader_id.insert(id),
                // A shader that fails here fails again in the draw.
                Err(_) => return,
            },
        };
        if let Some(id) = context.prepare_pipeline(gpu, pipeline_key(shader_id, self.cull(), targets), spawn) {
            self.pipelines.push((targets, id));
        }
    }

    /// How the masks cull: the far side of a limb tile projects inside the
    /// disc; culled, it doesn't overwrite the tile in front.
    fn cull(&self) -> CullFaceMode {
        if self.globe { CullFaceMode::back_ccw() } else { CullFaceMode::disabled() }
    }

    fn draw_in(
        &mut self,
        gpu: &mut dyn Gpu,
        masks: &[(UnwrappedTileID, u8)],
        target: DrawTarget,
        context: &mut Context,
    ) -> Result<(), GpuError> {
        let (Some(shader), Some(projections)) = (&self.shader, &self.projections) else {
            return Ok(());
        };
        let targets = target.targets;
        let shader_id = match self.shader_id {
            Some(id) => id,
            None => *self.shader_id.insert(context.shader(gpu, shader)?),
        };

        // The pipeline before the bindings, which can cost less after it
        // (`Gpu::create_bindings`).
        let pipeline = if let Some(&(_, id)) = self.pipelines.iter().find(|(cached, _)| *cached == targets) {
            id
        } else {
            let id = context.pipeline(gpu, &pipeline_key(shader_id, self.cull(), targets))?;
            self.pipelines.push((targets, id));
            id
        };

        let made = context.global_uniform_buffers().epoch();
        let bindings = match &self.bindings {
            Some((epoch, bindings)) if *epoch == made => bindings.id(),
            _ => {
                let bindings = bindings(gpu, context, shader_id, projections)?;
                self.bindings.insert((made, bindings)).1.id()
            }
        };

        let dynamic = dynamic_state(&target);
        // On the globe each mask is drawn with a border first, then exactly:
        // where a tile meets finer ones, its coarser edge leaves a sliver
        // between the masks that only a neighbor's border covers.
        let passes = if self.globe { 2 } else { 1 };
        let mut draws = 0u32;
        for pass in 0..passes {
            for (tile, stencil_ref) in masks {
                let Some((slot, keys)) = self.masks.get(tile) else {
                    debug_assert!(false, "no clipping mask for {tile:?}");
                    continue;
                };
                let Some(mesh) = self.meshes.get_mut(&keys[pass]) else {
                    continue;
                };
                let geometry = mesh.geometry(gpu, context, shader_id)?;
                gpu.draw(&Draw {
                    pipeline,
                    bindings,
                    geometry,
                    first_index: 0,
                    index_count: mesh.index_count,
                    base_vertex: 0,
                    first_instance: 0,
                    instance_count: 1,
                    global_index: *slot as u32,
                    dynamic: DynamicState { stencil_reference: *stencil_ref, ..dynamic },
                })?;
                draws += 1;
            }
        }
        context.rendering_stats().count_draws(draws);
        Ok(())
    }

    /// Clears the stencil of `target` to zero, but for what its scissor
    /// leaves out, by drawing, where the backend clears it so
    /// ([`StencilClearMethod::Draw`]).
    pub(crate) fn clear(&mut self, gpu: &mut dyn Gpu, target: DrawTarget, context: &mut Context) {
        if let Err(error) = self.clear_in(gpu, target, context) {
            context.fail(format!("Clearing the stencil failed: {error}"));
        }
    }

    fn clear_in(&mut self, gpu: &mut dyn Gpu, target: DrawTarget, context: &mut Context) -> Result<(), GpuError> {
        let Some(clear) = &mut self.clear else {
            return Ok(());
        };
        let shader = context.shader(gpu, &clear.shader)?;
        // Before the bindings, as in `draw_in`.
        let pipeline = context.pipeline(gpu, &pipeline_key(shader, CullFaceMode::disabled(), target.targets))?;
        let made = context.global_uniform_buffers().epoch();
        let bindings = match &clear.bindings {
            Some((epoch, bindings)) if *epoch == made => bindings.id(),
            _ => {
                let bindings = bindings(gpu, context, shader, &clear.projection)?;
                clear.bindings.insert((made, bindings)).1.id()
            }
        };
        let geometry = clear.mesh.geometry(gpu, context, shader)?;
        gpu.draw(&Draw {
            pipeline,
            bindings,
            geometry,
            first_index: 0,
            index_count: clear.mesh.index_count,
            base_vertex: 0,
            first_instance: 0,
            instance_count: 1,
            global_index: 0,
            dynamic: dynamic_state(&target),
        })?;
        context.rendering_stats().count_draws(1);
        Ok(())
    }
}

/// The bindings of the clipping mask `shader`: the `projections` storage buffer
/// and the global buffers.
fn bindings(
    gpu: &mut dyn Gpu,
    context: &Context,
    shader: ShaderId,
    projections: &Buffer,
) -> Result<Owned<BindingsId>, GpuError> {
    let global = context.global_uniform_buffers();
    let mut entries = Entries::new();
    for id in BlockBinding::all() {
        let buffer = if id == PROJECTION_ID { Some(projections) } else { global.get(id) };
        if let Some(buffer) = buffer {
            entries.push(BindGroupEntry::Buffer {
                id: id.into(),
                buffer: buffer.id(),
                offset: 0,
                size: buffer.size() as u64,
            });
        }
    }
    let bindings =
        gpu.create_bindings(&BindingsDesc { label: "clipping mask", shader, entries: entries.as_slice() })?;
    Ok(context.own(bindings, Vec::new()))
}

/// The pipeline of the clipping mask `shader` into `targets`, which writes
/// the draw's stencil reference over every pixel it covers, and nothing
/// else.
fn pipeline_key(shader: ShaderId, cull: CullFaceMode, targets: TargetFormats) -> PipelineKey {
    let stencil = StencilMode {
        test: Test::Always,
        ref_: 0,
        mask: 0xFF,
        fail: StencilOpType::Keep,
        depth_fail: StencilOpType::Keep,
        pass: StencilOpType::Replace,
    };
    let disabled = ColorMode::disabled();
    PipelineKey {
        shader,
        vertex_buffers: vec![layout()],
        state: FixedState {
            primitive: DrawModeType::Triangles,
            cull,
            blend: disabled.blend_function,
            color_mask: disabled.mask,
            depth: DepthState::from(&DepthMode::disabled()),
            stencil: StencilState::from(&stencil),
        },
        targets,
    }
}

/// The dynamic state of a draw into `target`, with a stencil reference of
/// zero.
fn dynamic_state(target: &DrawTarget) -> DynamicState {
    DynamicState {
        depth_range: DepthMode::disabled().range,
        scissor: target.scissor,
        stencil_reference: 0,
        blend_constant: ColorMode::disabled().blend_color,
        line_width: 1.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::with_context;

    #[test]
    fn unchanged_projections_skip_reupload() {
        with_context(|gpu, context| {
            let mut masks = ClipMasks::default();
            let tiles = [UnwrappedTileID::new(1, 0, 0), UnwrappedTileID::new(1, 1, 0)];
            let make_proj = |scale: f32| {
                move |tile: &UnwrappedTileID| ProjectionUBO {
                    matrix: Mat4::from_scale(Vec3::splat(scale + tile.canonical.x as f32)).to_cols_array(),
                    ..ProjectionUBO::default()
                }
            };

            masks.update(gpu, context, false, &tiles, make_proj(1.0));
            let after_first = context.stats().num_uniform_updates;

            // Identical tiles and projections skip writing the storage buffer.
            masks.update(gpu, context, false, &tiles, make_proj(1.0));
            assert_eq!(context.stats().num_uniform_updates, after_first);

            // Changed projection writes the storage buffer in place.
            masks.update(gpu, context, false, &tiles, make_proj(2.0));
            assert_eq!(context.stats().num_uniform_updates, after_first + 1);

            // Invalidating after a failed submission forces a rewrite of unchanged projections.
            context.write_dynamic_vertices_again();
            masks.update(gpu, context, false, &tiles, make_proj(2.0));
            assert_eq!(context.stats().num_uniform_updates, after_first + 2);
        });
    }
}
