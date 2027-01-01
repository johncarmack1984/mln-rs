//! Meshes, the GPU objects of what a draw draws, which the renderer keeps
//! between frames and makes again only when what they are made of changes,
//! and the buffers a frame's draws bind with the bindings made of them.
//!
//! A mesh owns what is its own, its own indexes and attribute data, and
//! holds what it shares with other meshes, its textures and the indexes and
//! vertices of buckets and static geometry, through handles of the context's
//! stores (`store`), which keep them while the mesh lasts. It binds no
//! uniform buffers: the frame that draws it does ([`DrawBuffers`]), so that
//! frames with buffers of their own can draw one mesh.
//!
//! A shader reads vertices as attributes, or, where the device binds vertex
//! buffers (`Caps::binds_vertex_buffers`), as a storage buffer that it
//! indexes itself (`Mesh::read_as_storage`).

use std::ops::Range;

use mln_gfx::color_mode::ColorMode;
use mln_gfx::cull_face_mode::CullFaceMode;
use mln_gfx::depth_mode::DepthMode;
use mln_gfx::draw_mode::DrawMode;
use mln_gfx::gfx_types::{AttributeDataType, PrimitiveType};
use mln_gfx::gpu::{
    BindGroupEntry, BindingsDesc, BindingsId, BufferId, BufferSlice, CompileJob, DepthState, Draw, DynamicState,
    FixedState, GeometryDesc, GeometryId, Gpu, GpuError, PipelineId, PipelineKey, SamplerId, ShaderId, ShaderKey,
    StencilState, TargetFormats, TextureId, VertexAttribute as GpuVertexAttribute, VertexBufferBinding,
    VertexBufferLayout, VertexStep,
};
use mln_gfx::shaders::bindings::{BUFFER_IDS, BlockBinding, MAX_TEXTURES, PerTexture, TextureSlot, VerticesBinding};
use mln_gfx::shaders::program::{Define, Program};
use mln_gfx::stencil_mode::StencilMode;
use mln_gfx::texture2d::SamplerState;
use mln_gfx::types::CullFaceSideType;
use mln_style::hash::HashMap;
use smallvec::SmallVec;

use crate::draw::context::Context;
use crate::draw::identity::SimpleIdentity;
use crate::draw::indexes::DrawIndexes;
use crate::draw::owned::{Held, Owned};
use crate::draw::range::DrawRange;
use crate::draw::resources::{Device, Resources};
use crate::draw::store::{IndexBuffer, MeshKey, Shared, Texture, WeakShared};
use crate::draw::uniform_buffer::UniformBufferArray;
use crate::draw::upload::{self, AttributeBindingArray, AttributeSlots};
use crate::draw::vertex::{VertexBinding, attributes_of, replace_attributes};
use crate::draw::vertex_attribute::VertexAttributeArray;
use crate::draw::vertices::{VertexBuffer, Vertices};
use crate::render::paint_parameters::DrawTarget;

/// The textures a draw binds, by the slots of its program's textures.
pub type Textures = PerTexture<Option<Texture>>;

/// The most vertex buffers a draw binds, WebGPU's default limit.
const MAX_VERTEX_BUFFERS: usize = 8;

/// What a mesh draws: its vertices, and the primitives its draw calls draw
/// of them.
pub(crate) struct DrawGeometry {
    /// The vertex attributes, by the names of the program's attributes.
    pub(crate) vertices: VertexAttributeArray,
    /// How many vertices the attributes hold, which an attribute the
    /// shader reads and the draw lacks gets default values for.
    pub(crate) vertex_count: usize,
    /// The primitive the draw calls draw.
    pub(crate) mode: DrawMode,
    pub(crate) indexes: DrawIndexes,
    /// What each draw call draws.
    pub(crate) ranges: Vec<DrawRange>,
    /// The attributes of each instance, for a draw of instances.
    pub(crate) instances: Option<VertexAttributeArray>,
}

/// `count` vertices of `data_type` in `data` as the vertex attribute `name`,
/// none where there are no vertices.
#[must_use]
pub(crate) fn raw_vertices(
    name: &'static str,
    data: Vec<u8>,
    count: usize,
    data_type: AttributeDataType,
) -> VertexAttributeArray {
    let mut attributes = VertexAttributeArray::new();
    if count == 0 || data.is_empty() {
        return attributes;
    }
    attributes.set_own(name, data_type, data);
    attributes
}

/// The most vertices a draw's shader reads as storage buffers.
const MAX_STORAGE_VERTICES: usize = 3;

/// The most entries bindings have.
const MAX_ENTRIES: usize = BUFFER_IDS + MAX_STORAGE_VERTICES + MAX_TEXTURES;

/// The entries of bindings, on the stack: at most a buffer at each uniform
/// buffer id, one of each of the vertices read as storage buffers, and a
/// texture at each texture slot.
pub(crate) struct Entries {
    entries: [BindGroupEntry; MAX_ENTRIES],
    len: usize,
}

impl Entries {
    pub(crate) fn new() -> Entries {
        let none = BindGroupEntry::Texture {
            slot: TextureSlot::default(),
            texture: TextureId::default(),
            sampler: SamplerId::default(),
        };
        Entries { entries: [none; MAX_ENTRIES], len: 0 }
    }

    pub(crate) fn push(&mut self, entry: BindGroupEntry) {
        self.entries[self.len] = entry;
        self.len += 1;
    }

    pub(crate) fn as_slice(&self) -> &[BindGroupEntry] {
        &self.entries[..self.len]
    }
}

/// The vertex that a geometry's per-vertex buffers start at
/// ([`segment_geometry`]), and the geometry. Ranges that start at a vertex
/// a [`Draw::base_vertex`] holds draw the geometry from vertex 0 at their
/// base vertex; one that starts past it draws a geometry from its first
/// vertex at base vertex 0 ([`segment_start`]).
type SegmentGeometry = (usize, Owned<GeometryId>);

/// The vertex that the geometry of a range from `base_vertex` starts its
/// per-vertex buffers at, and the base vertex the range draws it at.
fn segment_start(base_vertex: i32) -> Result<(usize, u16), GpuError> {
    let start =
        usize::try_from(base_vertex).map_err(|_| GpuError::invalid(format!("a base vertex of {base_vertex}")))?;
    Ok(u16::try_from(start).map_or((start, 0), |base_vertex| (0, base_vertex)))
}

/// The shader, vertex slots, and index buffer that [`segment_geometry`]
/// binds into a GPU geometry.
struct GeometryParts<'a> {
    shader: ShaderId,
    slots: &'a [VertexSlot],
    index_buffer: BufferId,
    index_held: Option<Held>,
}

/// The geometry of `parts.slots`, with `parts.index_buffer`, whose per-vertex
/// buffers start `start` vertices into theirs, holding what it is made of.
fn segment_geometry(
    gpu: &mut dyn Gpu,
    context: &Context,
    parts: GeometryParts<'_>,
    start: usize,
) -> Result<Owned<GeometryId>, GpuError> {
    let GeometryParts { shader, slots, index_buffer, index_held } = parts;
    // On the stack: the geometry's handles take the allocation.
    let buffers: Vec<VertexBufferBinding<'_>> = slots
        .iter()
        .map(|slot| {
            let skipped = match slot.layout.step {
                VertexStep::Vertex => start as u64 * u64::from(slot.layout.stride),
                VertexStep::Instance => 0,
            };
            VertexBufferBinding {
                layout: &slot.layout,
                slice: BufferSlice { buffer: slot.buffer, offset: slot.offset + skipped },
            }
        })
        .collect();
    let geometry = gpu.create_geometry(&GeometryDesc { shader, vertex_buffers: &buffers, index_buffer })?;
    // Of the exact length: geometry is made as tiles come.
    let len = slots.iter().filter(|slot| slot.held.is_some()).count() + usize::from(index_held.is_some());
    let mut held = Vec::with_capacity(len);
    held.extend(slots.iter().filter_map(|slot| slot.held.clone()).chain(index_held));
    Ok(context.own(geometry, held))
}

/// A vertex buffer a draw binds, what keeps it where others share it, and
/// how its pipeline reads it.
struct VertexSlot {
    buffer: BufferId,
    held: Option<Held>,
    offset: u64,
    layout: VertexBufferLayout,
}

/// Maximum number of cached mesh bindings scanned linearly on cursor miss
/// before maintaining a secondary hash index.
const LINEAR_BINDINGS_LIMIT: usize = 16;

/// Resolved `(TextureId, SamplerId)` bindings for each texture slot.
type BoundTextures = PerTexture<Option<(TextureId, SamplerId)>>;

/// The bindings a frame made of a mesh, while the mesh lasts.
struct MeshBindings {
    mesh_id: SimpleIdentity,
    bindings: Owned<BindingsId>,
    global_epoch: u64,
    mesh_epoch: u64,
    texture_epoch: u64,
    mesh: WeakShared<MeshKey>,
    /// Resolved texture bindings, boxed lazily only for meshes that sample
    /// textures, and checked only when `texture_epoch` changes so unrelated
    /// texture resizes don't rebuild unchanged GPU bind groups.
    textures: Option<Box<BoundTextures>>,
}

/// The uniform and storage buffers that a frame's draws bind, by id, and
/// the bindings of each mesh the draws drew, made of them, of the context's
/// global buffers and of the mesh's textures and vertices read as storage
/// buffers. The bindings of a mesh go when the mesh drops, by the next
/// [`sweep`](Self::sweep), and all of them when a buffer is made or
/// replaced, before the buffer they were made of goes.
#[derive(Default)]
pub(crate) struct DrawBuffers {
    buffers: UniformBufferArray,
    /// Cached mesh bindings in draw order so steady-state frames hit on the
    /// cursor index without hashing.
    entries: Vec<MeshBindings>,
    /// Secondary lookup index populated only when `entries.len() > LINEAR_BINDINGS_LIMIT`.
    index: HashMap<SimpleIdentity, usize>,
}

impl DrawBuffers {
    /// Writes `value` to the uniform buffer `id`, as
    /// [`UniformBufferArray::write_pod`] does.
    pub(crate) fn write_pod<T: bytemuck::Pod>(
        &mut self,
        gpu: &mut dyn Gpu,
        id: BlockBinding,
        value: &T,
        device: &mut Device,
    ) {
        let epoch = self.buffers.epoch();
        let _replaced = self.buffers.write_pod(gpu, id, value, device);
        self.made(epoch);
    }

    /// Writes `data`, the bytes of a block, to the uniform buffer `id`, as
    /// [`UniformBufferArray::write_uniform`] does.
    pub(crate) fn write_uniform(&mut self, gpu: &mut dyn Gpu, id: BlockBinding, data: &[u8], device: &mut Device) {
        let epoch = self.buffers.epoch();
        let _replaced = self.buffers.write_uniform(gpu, id, data, device);
        self.made(epoch);
    }

    /// Writes `data` to the storage buffer `id`, as
    /// [`UniformBufferArray::write_storage`] does.
    pub(crate) fn write_storage(&mut self, gpu: &mut dyn Gpu, id: BlockBinding, data: &[u8], device: &mut Device) {
        let epoch = self.buffers.epoch();
        let _replaced = self.buffers.write_storage(gpu, id, data, device);
        self.made(epoch);
    }

    /// Drops the bindings where a write since the buffers were at `epoch`
    /// made or replaced a buffer, which they don't bind.
    fn made(&mut self, epoch: u64) {
        if self.buffers.epoch() != epoch {
            self.entries.clear();
            self.index.clear();
        }
    }

    /// Drops the bindings of the meshes that dropped.
    pub(crate) fn sweep(&mut self) {
        if self.entries.iter().all(|made| made.mesh.is_held()) {
            return;
        }
        self.entries.retain(|made| made.mesh.is_held());
        if !self.index.is_empty() {
            self.index.clear();
            if self.entries.len() > LINEAR_BINDINGS_LIMIT {
                self.index.extend(self.entries.iter().enumerate().map(|(i, entry)| (entry.mesh_id, i)));
            }
        }
    }

    fn find(&self, id: SimpleIdentity, hint: usize) -> Option<usize> {
        if let Some(entry) = self.entries.get(hint)
            && entry.mesh_id == id
        {
            return Some(hint);
        }
        if self.index.is_empty() {
            self.entries.iter().position(|entry| entry.mesh_id == id)
        } else {
            self.index.get(&id).copied()
        }
    }

    fn remove_entry(&mut self, idx: usize) {
        let removed = self.entries.swap_remove(idx);
        if !self.index.is_empty() {
            self.index.remove(&removed.mesh_id);
            if let Some(moved) = self.entries.get(idx) {
                self.index.insert(moved.mesh_id, idx);
            }
        }
    }

    /// The bindings of what `mesh`'s shader, `shader_id` on `gpu`, reads of
    /// the context's global buffers, the frame's buffers, and the mesh's
    /// textures and vertices read as storage buffers, made again where one
    /// of them changed since the frame last drew the mesh.
    #[inline]
    fn bindings(
        &mut self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        mesh: &DrawObjects,
        shader_id: ShaderId,
        cursor: &mut usize,
    ) -> Result<BindingsId, GpuError> {
        let global_epoch = context.global_uniform_buffers().epoch();
        let texture_epoch = if mesh.has_textures { context.texture_binding_epoch() } else { 0 };
        if let Some(made) = self.entries.get(*cursor)
            && made.mesh_id == mesh.id
            && made.global_epoch == global_epoch
            && made.mesh_epoch == mesh.bindings_epoch
            && made.texture_epoch == texture_epoch
        {
            *cursor += 1;
            return Ok(made.bindings.id());
        }
        self.bindings_slow(gpu, context, mesh, shader_id, global_epoch, texture_epoch, cursor)
    }

    #[cold]
    #[expect(clippy::too_many_arguments, reason = "cold slow path split from DrawBuffers::bindings")]
    fn bindings_slow(
        &mut self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        mesh: &DrawObjects,
        shader_id: ShaderId,
        global_epoch: u64,
        texture_epoch: u64,
        cursor: &mut usize,
    ) -> Result<BindingsId, GpuError> {
        let entry_idx = self.find(mesh.id, *cursor);
        if let Some(idx) = entry_idx {
            let made = &self.entries[idx];
            if made.global_epoch == global_epoch
                && made.mesh_epoch == mesh.bindings_epoch
                && made.texture_epoch == texture_epoch
            {
                *cursor = idx + 1;
                return Ok(made.bindings.id());
            }
        }

        let program = mesh.shader.program();
        let mut textures = PerTexture::default();
        let mut any_texture = false;
        if mesh.has_textures {
            for slot in sampled_slots(program) {
                if let Some(texture) = mesh.textures[slot].as_ref() {
                    textures[slot] = Some(context.texture_binding(gpu, texture, mesh.samplers[slot])?);
                    any_texture = true;
                }
            }
        }
        // Re-read after `texture_binding`, which may have created a GPU texture
        // and bumped the epoch on first use.
        let texture_epoch = if mesh.has_textures { context.texture_binding_epoch() } else { 0 };

        if let Some(idx) = entry_idx {
            let made = &mut self.entries[idx];
            let same_textures = match &made.textures {
                Some(prev) => any_texture && **prev == textures,
                None => !any_texture,
            };
            if made.global_epoch == global_epoch && made.mesh_epoch == mesh.bindings_epoch && same_textures {
                made.texture_epoch = texture_epoch;
                *cursor = idx + 1;
                return Ok(made.bindings.id());
            }
        }

        let global = context.global_uniform_buffers();
        let mut entries = Entries::new();
        for id in BlockBinding::all() {
            // The frame's buffer wins over the global one.
            let buffer = self.buffers.get(id).or_else(|| global.get(id));
            if let Some(buffer) = buffer {
                entries.push(BindGroupEntry::Buffer {
                    id: id.into(),
                    buffer: buffer.id(),
                    offset: 0,
                    size: buffer.size() as u64,
                });
            }
        }
        let mut held = Vec::new();
        if context.caps().binds_vertex_buffers() {
            for (id, vertices, buffer) in &mesh.storage_vertices {
                let size = context.vertices(vertices).map_or(0, |stored| stored.count() * stored.vertex_size());
                if let Some(buffer) = buffer.filter(|_| size > 0) {
                    entries.push(BindGroupEntry::Buffer { id: (*id).into(), buffer, offset: 0, size: size as u64 });
                    held.push(vertices.held());
                }
            }
        }
        if any_texture {
            for (slot, binding) in textures.iter() {
                if let &Some((texture, sampler)) = binding {
                    entries.push(BindGroupEntry::Texture { slot, texture, sampler });
                }
            }
            held.extend(
                sampled_slots(program)
                    .filter_map(|slot| context.gpu_texture(mesh.textures[slot].as_ref()?).cloned().map(Held::Texture)),
            );
        }
        let bindings = match gpu.create_bindings(&BindingsDesc {
            label: program.name,
            shader: shader_id,
            entries: entries.as_slice(),
        }) {
            Ok(bindings) => bindings,
            Err(error) => {
                if let Some(idx) = entry_idx {
                    self.remove_entry(idx);
                }
                return Err(error);
            }
        };
        let made = MeshBindings {
            mesh_id: mesh.id,
            bindings: context.own(bindings, held),
            global_epoch,
            mesh_epoch: mesh.bindings_epoch,
            texture_epoch,
            mesh: mesh.handle.clone(),
            textures: any_texture.then(|| Box::new(textures)),
        };
        if let Some(idx) = entry_idx {
            self.entries[idx] = made;
            *cursor = idx + 1;
        } else {
            let idx = self.entries.len();
            self.entries.push(made);
            if !self.index.is_empty() {
                self.index.insert(mesh.id, idx);
            } else if self.entries.len() > LINEAR_BINDINGS_LIMIT {
                self.index.extend(self.entries.iter().enumerate().map(|(i, entry)| (entry.mesh_id, i)));
            }
            *cursor = idx + 1;
        }
        Ok(bindings)
    }

    /// The frame's bindings of `mesh`, as a draw of it binds them.
    #[cfg(test)]
    pub(crate) fn bind(
        &mut self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        mesh: &Mesh,
    ) -> Result<BindingsId, GpuError> {
        let objects = context.take_mesh(mesh).ok_or_else(|| GpuError::unknown_id("mesh"))?;
        let mut cursor = 0;
        let bound = context
            .shader(gpu, &objects.shader)
            .and_then(|shader| self.bindings(gpu, context, &objects, shader, &mut cursor));
        context.put_mesh(mesh, objects);
        bound
    }

    /// How many meshes the frame keeps bindings of.
    #[cfg(test)]
    pub(crate) fn bound_meshes(&self) -> usize {
        self.entries.len()
    }
}

/// What, besides the draw's own state, a draw's pipeline depends on.
#[derive(Clone, Copy, PartialEq)]
struct PipelineVariant {
    depth: DepthState,
    stencil: StencilState,
    targets: TargetFormats,
}

/// One draw of a mesh among its group's: its index there, at which shaders
/// read its entries in the group's storage buffers, and the mesh's ranges
/// it draws, `None` for all of them.
#[derive(Clone, Copy)]
pub(crate) struct DrawAt<'a> {
    pub(crate) global_index: u32,
    pub(crate) ranges: Option<&'a Range<usize>>,
}

/// Geometry drawn with one program, and the GPU objects that draw it: its
/// vertices, indexes and the ranges it draws of them, the textures it binds, the color and cull
/// modes it draws with, and the shader, pipelines and geometry it made of
/// them on the context's `Gpu`, which it makes again when what they are made
/// of changes. The frames that draw it bind it with their buffers
/// ([`DrawBuffers`]).
pub(crate) struct DrawObjects {
    /// Tells the mesh apart from the others, and orders it after those made
    /// before it.
    id: SimpleIdentity,
    /// The mesh's handles, which the frames' bindings of it last while one
    /// does.
    handle: WeakShared<MeshKey>,
    shader: ShaderKey,
    vertex_attributes: VertexAttributeArray,
    /// The attributes of each instance, for a draw of instances.
    instance_attributes: Option<VertexAttributeArray>,
    /// Whether the vertex attributes changed since the last upload, which
    /// then binds them all again; true until the first.
    vertex_attributes_changed: bool,
    /// Whether the instance attributes changed since the last upload, as
    /// `vertex_attributes_changed` says of the vertex attributes.
    instance_attributes_changed: bool,
    /// Where the program's vertex and instance attributes are in the
    /// attribute arrays.
    vertex_slots_of: AttributeSlots,
    instance_slots_of: AttributeSlots,
    /// The textures it binds, by slot.
    textures: Textures,
    /// Whether any slot in `textures` holds a texture.
    has_textures: bool,
    /// The states it samples them with, by slot, in place of the textures'
    /// own.
    samplers: PerTexture<Option<SamplerState>>,
    /// The vertices the shader reads as storage buffers, each with the
    /// buffer id it binds at and its buffer as of the last upload.
    storage_vertices: Vec<(VerticesBinding, VertexBuffer, Option<BufferId>)>,
    /// Incremented whenever the mesh's own bind-group inputs (storage buffers,
    /// shader defines, texture handles, or sampler overrides) change.
    bindings_epoch: u64,
    /// Whether the mesh itself changed or has not yet completed a clean upload.
    upload_dirty: bool,
    /// Whether any vertex, instance, storage, or index buffer read by this
    /// mesh is dynamic.
    has_dynamic_buffers: bool,
    /// Whether `indexes` is a dynamic index buffer.
    has_dynamic_indexes: bool,
    /// The context upload epoch (`dynamic_upload_epoch` when
    /// `has_dynamic_buffers`, else `static_upload_epoch`) at the last clean
    /// upload.
    uploaded_epoch: u64,
    /// Cached GPU buffer ID of `indexes` once uploaded; cleared on
    /// `replace_indexes`.
    uploaded_index_buffer: Option<BufferId>,
    color_mode: ColorMode,
    cull_face_mode: CullFaceMode,

    mode: DrawMode,
    ranges: Vec<DrawRange>,
    indexes: DrawIndexes,
    vertex_count: usize,
    attribute_bindings: AttributeBindingArray,
    instance_bindings: AttributeBindingArray,
    /// The vertex buffers of the bindings, `None` until a draw after either
    /// changes computes them.
    vertex_slots: Option<Vec<VertexSlot>>,
    /// The context's shader of the draw's, once it drew.
    shader_id: Option<ShaderId>,
    /// The pipelines it drew with, for its shader, `pipeline_layouts`, color
    /// and cull modes as they are. Inline for the common 1-2 variants.
    pipelines: SmallVec<[(PipelineVariant, PipelineId); 2]>,
    /// The vertex buffer layouts of the vertex slots the pipelines were made
    /// for.
    pipeline_layouts: Vec<VertexBufferLayout>,
    /// The index buffer its geometry was made with, and the geometry of its
    /// vertex slots from vertex 0 and from each vertex past `u16::MAX` that
    /// a range starts at. Inline for the one from vertex 0: most meshes draw
    /// nothing past it.
    geometry: Option<(BufferId, SmallVec<[SegmentGeometry; 1]>)>,
}

/// The pass state a draw's pipeline depends on besides its mesh's own.
#[derive(Clone, Copy)]
pub(crate) struct PipelinePass {
    pub(crate) depth: DepthState,
    pub(crate) stencil: StencilState,
    pub(crate) targets: TargetFormats,
}

impl DrawObjects {
    /// The objects of `geometry`, drawn with `shader` in `color_mode` and
    /// `cull_face_mode`, binding `textures`.
    #[must_use]
    pub(crate) fn new(
        shader: ShaderKey,
        color_mode: ColorMode,
        cull_face_mode: CullFaceMode,
        geometry: DrawGeometry,
        textures: Textures,
    ) -> Self {
        let DrawGeometry { vertices, vertex_count, mode, indexes, ranges, instances } = geometry;
        let has_textures = textures.iter().any(|(_, texture)| texture.is_some());
        DrawObjects {
            id: SimpleIdentity::new(),
            handle: WeakShared::default(),
            shader,
            vertex_attributes: vertices,
            instance_attributes: instances,
            vertex_attributes_changed: true,
            instance_attributes_changed: true,
            vertex_slots_of: AttributeSlots::default(),
            instance_slots_of: AttributeSlots::default(),
            textures,
            has_textures,
            samplers: PerTexture::default(),
            storage_vertices: Vec::new(),
            bindings_epoch: 0,
            upload_dirty: true,
            has_dynamic_buffers: false,
            has_dynamic_indexes: false,
            uploaded_epoch: 0,
            uploaded_index_buffer: None,
            color_mode,
            cull_face_mode,
            mode,
            ranges,
            indexes,
            vertex_count,
            attribute_bindings: Vec::new(),
            instance_bindings: Vec::new(),
            vertex_slots: None,
            shader_id: None,
            pipelines: SmallVec::new(),
            pipeline_layouts: Vec::new(),
            geometry: None,
        }
    }

    /// Whether this mesh's buffers and textures are already uploaded for the
    /// given context upload epochs and need no work in [`upload`](Self::upload).
    #[inline]
    #[must_use]
    pub(crate) fn is_upload_clean(&self, dynamic_epoch: u64, static_epoch: u64) -> bool {
        if self.upload_dirty {
            return false;
        }
        let target_epoch = if self.has_dynamic_buffers { dynamic_epoch } else { static_epoch };
        self.uploaded_epoch == target_epoch
    }

    /// Uploads the indexes, vertex attributes, vertices read as storage
    /// buffers and textures, where they changed since the last upload.
    pub(crate) fn upload(&mut self, gpu: &mut dyn Gpu, context: &mut Context) {
        if self.is_upload_clean(context.dynamic_upload_epoch(), context.static_upload_epoch()) {
            return;
        }
        if let Err(error) = self.upload_in(gpu, context) {
            context.fail(format!("Uploading {} failed: {error}", self.shader.program().name));
        }
    }

    fn upload_in(&mut self, gpu: &mut dyn Gpu, context: &mut Context) -> Result<(), GpuError> {
        let was_dirty = self.upload_dirty;
        let program = self.shader.program();
        if self.uploaded_index_buffer.is_none() || self.has_dynamic_indexes || was_dirty {
            if self.indexes.buffer(context).is_none() && self.indexes.len(context) == 0 {
                debug_assert!(false, "a draw of {} has no index data", program.name);
                return Ok(());
            }
            self.indexes.upload(gpu, context)?;
            self.uploaded_index_buffer = self.indexes.buffer(context);
        }

        // An attribute binds again where its array changed, or where the
        // upload writes what it reads, which may be new. A failed upload
        // leaves the attributes changed, so the next binds them again.
        if self.vertex_attributes_changed
            || upload::needs_upload(context, &self.vertex_attributes, &self.vertex_slots_of)
        {
            let updated = upload::update_attribute_bindings(
                gpu,
                context,
                &self.shader,
                program.attributes,
                self.vertex_count,
                upload::AttributeBindingState {
                    overrides: &mut self.vertex_attributes,
                    slots: &mut self.vertex_slots_of,
                    bindings: &mut self.attribute_bindings,
                },
            );
            if !matches!(updated, Ok(false)) {
                self.vertex_slots = None;
                self.geometry = None;
            }
            updated?;
        }

        let changed = self.instance_attributes_changed;
        if let Some(attrs) = self
            .instance_attributes
            .as_mut()
            .filter(|attrs| changed || upload::needs_upload(context, attrs, &self.instance_slots_of))
        {
            let instance_count = attrs.min_count();
            let updated = upload::update_attribute_bindings(
                gpu,
                context,
                &self.shader,
                program.instance_attributes,
                instance_count,
                upload::AttributeBindingState {
                    overrides: attrs,
                    slots: &mut self.instance_slots_of,
                    bindings: &mut self.instance_bindings,
                },
            );
            if !matches!(updated, Ok(false)) {
                self.vertex_slots = None;
                self.geometry = None;
            }
            updated?;
        }

        self.vertex_attributes_changed = false;
        self.instance_attributes_changed = false;

        if context.caps().binds_vertex_buffers() {
            for (_, vertices, bound) in &mut self.storage_vertices {
                let buffer = context.upload_vertices(gpu, vertices)?;
                if *bound != buffer {
                    *bound = buffer;
                    self.bindings_epoch += 1;
                }
            }
        }

        let mut all_uploaded = self.uploaded_index_buffer.is_some();
        if self.has_textures {
            for texture in self.textures.iter().filter_map(|(_, texture)| texture.as_ref()) {
                if let Err(error) = context.upload_texture(gpu, texture) {
                    all_uploaded = false;
                    context.fail(format!("Uploading a texture failed: {error}"));
                }
            }
        }

        if was_dirty {
            self.has_dynamic_indexes = self.indexes.is_dynamic(context);
            self.has_dynamic_buffers = self.has_dynamic_indexes
                || upload::has_dynamic_vertices(context, &self.vertex_attributes, &self.vertex_slots_of)
                || self
                    .instance_attributes
                    .as_ref()
                    .is_some_and(|attrs| upload::has_dynamic_vertices(context, attrs, &self.instance_slots_of))
                || (context.caps().binds_vertex_buffers()
                    && self
                        .storage_vertices
                        .iter()
                        .any(|(_, vertices, _)| context.vertices(vertices).is_some_and(Vertices::is_dynamic)));
        }

        if all_uploaded {
            self.upload_dirty = false;
            self.uploaded_epoch =
                if self.has_dynamic_buffers { context.dynamic_upload_epoch() } else { context.static_upload_epoch() };
        }

        Ok(())
    }

    /// The program the mesh draws with.
    #[must_use]
    pub(crate) fn program(&self) -> &'static Program {
        self.shader.program()
    }

    /// Draws the ranges `at` selects into `target`'s open pass on `gpu`,
    /// the context's, with `depth_mode` and `stencil_mode`, binding the
    /// buffers of the draws in `frame`. Returns whether it didn't fail; a
    /// draw that fails fails the frame
    /// ([`Context::fail`](crate::draw::context::Context::fail)).
    #[expect(clippy::too_many_arguments, reason = "hot draw dispatch passes per-group state by value/ref")]
    pub(crate) fn draw(
        &mut self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        target: DrawTarget,
        frame: &mut DrawBuffers,
        bindings_cursor: &mut usize,
        depth_mode: DepthMode,
        stencil_mode: StencilMode,
        at: DrawAt<'_>,
    ) -> bool {
        let drawn = self.draw_in(gpu, context, target, frame, bindings_cursor, depth_mode, stencil_mode, at);
        if let Err(error) = &drawn {
            context.fail(format!("Drawing {} failed: {error}", self.shader.program().name));
        }
        drawn.is_ok()
    }

    /// The shader the objects draw with, made through `gpu` on first use.
    #[inline]
    fn shader_id(&mut self, gpu: &mut dyn Gpu, context: &mut Context) -> Result<ShaderId, GpuError> {
        match self.shader_id {
            Some(id) => Ok(id),
            None => self.resolve_shader_id(gpu, context),
        }
    }

    #[cold]
    fn resolve_shader_id(&mut self, gpu: &mut dyn Gpu, context: &mut Context) -> Result<ShaderId, GpuError> {
        Ok(*self.shader_id.insert(context.shader(gpu, &self.shader)?))
    }

    /// Populates `vertex_slots` from current attribute bindings when invalidated;
    /// new buffers in the layouts of the old ones keep cached pipelines.
    fn ensure_vertex_slots(&mut self) {
        if self.vertex_slots.is_none() {
            let slots = vertex_slots(self.shader.program(), &self.attribute_bindings, &self.instance_bindings);
            let layouts = slots.iter().map(|slot| &slot.layout);
            if !layouts.clone().eq(self.pipeline_layouts.iter()) {
                self.pipeline_layouts = layouts.cloned().collect();
                self.pipelines.clear();
            }
            self.vertex_slots = Some(slots);
        }
    }

    fn make_pipeline_key(&self, shader_id: ShaderId, variant: PipelineVariant) -> PipelineKey {
        PipelineKey {
            shader: shader_id,
            vertex_buffers: self.pipeline_layouts.clone(),
            state: fixed_state(self.mode.kind, variant, &self.color_mode, self.cull_face_mode),
            targets: variant.targets,
        }
    }

    #[cold]
    fn resolve_pipeline(
        &mut self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        shader_id: ShaderId,
        variant: PipelineVariant,
    ) -> Result<PipelineId, GpuError> {
        self.ensure_vertex_slots();
        if let Some(pos) = self.pipelines.iter().position(|(cached, _)| *cached == variant) {
            let id = self.pipelines[pos].1;
            if pos > 0 {
                self.pipelines.swap(0, pos);
            }
            return Ok(id);
        }
        let key = self.make_pipeline_key(shader_id, variant);
        let id = context.pipeline(gpu, &key)?;
        self.pipelines.push((variant, id));
        let last = self.pipelines.len() - 1;
        if last > 0 {
            self.pipelines.swap(0, last);
        }
        Ok(id)
    }

    /// Only triangles have faces. Some backends can cull just one side,
    /// so discard fully culled triangles before making a pipeline.
    #[inline]
    fn fully_culled(&self) -> bool {
        self.cull_face_mode.enabled
            && self.cull_face_mode.side == CullFaceSideType::FrontAndBack
            && self.mode.primitive_type() == PrimitiveType::Triangle
    }

    fn draws_nothing(&self, ranges: Option<&Range<usize>>) -> bool {
        self.fully_culled() || selected(&self.ranges, ranges).iter().all(|range| range.index_count == 0)
    }

    /// Starts compiling, through `gpu`, the pipeline the objects would draw
    /// with in `pass` for `ranges`, unless they have it
    /// ([`Context::prepare_pipeline`]), as a draw of them makes it; a draw of
    /// them takes what the compile made. Makes their shader.
    pub(crate) fn prepare_pipeline(
        &mut self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        pass: PipelinePass,
        ranges: Option<&Range<usize>>,
        spawn: &mut dyn FnMut(CompileJob),
    ) -> Result<(), GpuError> {
        if self.draws_nothing(ranges) {
            return Ok(());
        }
        let shader_id = self.shader_id(gpu, context)?;
        let variant = PipelineVariant { depth: pass.depth, stencil: pass.stencil, targets: pass.targets };
        self.ensure_vertex_slots();
        if !self.pipelines.iter().any(|(cached, _)| *cached == variant) {
            let key = self.make_pipeline_key(shader_id, variant);
            if let Some(id) = context.prepare_pipeline(gpu, key, spawn) {
                self.pipelines.push((variant, id));
            }
        }
        Ok(())
    }

    #[cold]
    fn resolve_index_buffer(&mut self, context: &Context) -> Result<BufferId, GpuError> {
        if let Some(id) = self.indexes.buffer(context) {
            self.uploaded_index_buffer = Some(id);
            return Ok(id);
        }
        // Only a failed upload, which failed the frame, leaves a draw
        // without its indexes.
        debug_assert!(
            context.device_failed(),
            "a draw of {} draws indexes it didn't upload",
            self.shader.program().name
        );
        Err(GpuError::invalid("its indexes aren't uploaded"))
    }

    #[expect(clippy::too_many_arguments, reason = "hot draw dispatch passes per-group state by value/ref")]
    fn draw_in(
        &mut self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        target: DrawTarget,
        frame: &mut DrawBuffers,
        bindings_cursor: &mut usize,
        depth_mode: DepthMode,
        stencil_mode: StencilMode,
        at: DrawAt<'_>,
    ) -> Result<(), GpuError> {
        let DrawAt { global_index, ranges: at_ranges } = at;
        let index_buffer = match self.uploaded_index_buffer {
            Some(id) => id,
            None => self.resolve_index_buffer(context)?,
        };

        if self.fully_culled() || selected(&self.ranges, at_ranges).iter().all(|range| range.index_count == 0) {
            return Ok(());
        }
        let shader_id = self.shader_id(gpu, context)?;
        let mode = self.mode;
        let variant = PipelineVariant {
            depth: DepthState::from(&depth_mode),
            stencil: StencilState::from(&stencil_mode),
            targets: target.targets,
        };
        let pipeline = if self.vertex_slots.is_some()
            && let Some(&(_, id)) = self.pipelines.first().filter(|(cached, _)| *cached == variant)
        {
            id
        } else {
            self.resolve_pipeline(gpu, context, shader_id, variant)?
        };
        // After the pipeline, as bindings can cost less after one
        // (`Gpu::create_bindings`).
        let bindings = frame.bindings(gpu, context, self, shader_id, bindings_cursor)?;
        let ranges = selected(&self.ranges, at_ranges);
        let Some(slots) = &self.vertex_slots else {
            return Err(GpuError::invalid("its vertex slots aren't made"));
        };
        let geometries = match &mut self.geometry {
            Some((indices, geometries)) if *indices == index_buffer => geometries,
            geometry => &mut geometry.insert((index_buffer, SmallVec::new())).1,
        };
        let line_width = if mode.primitive_type() == PrimitiveType::Line { mode.size } else { 1.0 };
        let dynamic = DynamicState {
            depth_range: depth_mode.range,
            scissor: target.scissor,
            stencil_reference: stencil_mode.ref_,
            blend_constant: self.color_mode.blend_color,
            line_width,
        };
        let mut draws = 0u32;
        for range in ranges {
            if range.index_count == 0 {
                continue;
            }
            let (start, base_vertex) = segment_start(range.base_vertex)?;
            let geometry = if let Some((_, geometry)) = geometries.first().filter(|(at, _)| *at == start) {
                geometry.id()
            } else {
                resolve_segment_geometry(
                    geometries,
                    gpu,
                    context,
                    GeometryParts { shader: shader_id, slots, index_buffer, index_held: self.indexes.held() },
                    start,
                )?
            };
            gpu.draw(&Draw {
                pipeline,
                bindings,
                geometry,
                first_index: range.first_index,
                index_count: range.index_count,
                base_vertex,
                first_instance: range.first_instance,
                instance_count: range.instance_count,
                global_index,
                dynamic,
            })?;
            draws += 1;
        }
        context.rendering_stats().count_draws(draws);
        Ok(())
    }

    /// The vertex attributes, to change, which the next upload binds again.
    /// The draw drops its geometry where they have values of their own,
    /// whose buffers a change may drop.
    pub(crate) fn vertex_attributes_mut(&mut self) -> &mut VertexAttributeArray {
        self.vertex_attributes_changed = true;
        self.upload_dirty = true;
        if self.vertex_attributes.has_own() {
            self.geometry = None;
        }
        &mut self.vertex_attributes
    }

    /// The attributes the paint values are read into, to change, which the
    /// next upload binds again: the instance attributes of a draw of
    /// instances, else the vertex attributes.
    pub(crate) fn paint_attributes_mut(&mut self) -> &mut VertexAttributeArray {
        let (attributes, changed) = match &mut self.instance_attributes {
            Some(instances) => (instances, &mut self.instance_attributes_changed),
            None => (&mut self.vertex_attributes, &mut self.vertex_attributes_changed),
        };
        *changed = true;
        self.upload_dirty = true;
        if attributes.has_own() {
            self.geometry = None;
        }
        attributes
    }

    /// Makes `vertices` what the shader reads as the storage buffer `id`,
    /// on a device that binds vertex buffers; nothing with `None`. The next
    /// upload writes them, and the draws after it bind their buffer.
    pub(crate) fn read_as_storage(&mut self, id: VerticesBinding, vertices: Option<VertexBuffer>) {
        self.storage_vertices.retain(|(at, ..)| *at != id);
        debug_assert!(vertices.is_none() || self.storage_vertices.len() < MAX_STORAGE_VERTICES);
        if let Some(vertices) = vertices {
            self.storage_vertices.push((id, vertices, None));
        }
        self.upload_dirty = true;
        self.bindings_epoch += 1;
    }

    /// The buffer the draws bind as the storage buffer `id`, of the
    /// vertices read there as of the last upload.
    #[cfg(test)]
    pub(crate) fn storage_buffer(&self, id: VerticesBinding) -> Option<BufferId> {
        self.storage_vertices.iter().find(|(at, ..)| *at == id).and_then(|&(_, _, buffer)| buffer)
    }

    /// Whether the draw draws instances.
    #[must_use]
    pub(crate) fn has_instances(&self) -> bool {
        self.instance_attributes.is_some()
    }

    pub(crate) fn uses_texture(&self, texture: &Texture) -> bool {
        self.textures.iter().any(|(_, bound)| bound.as_ref() == Some(texture))
    }

    /// The texture it binds at its program's texture slot `slot`.
    #[must_use]
    pub(crate) fn texture(&self, slot: TextureSlot) -> Option<&Texture> {
        self.textures[slot].as_ref()
    }

    /// Makes `texture` the one it binds at its program's texture slot
    /// `slot`.
    pub(crate) fn set_texture(&mut self, slot: TextureSlot, texture: Option<&Texture>) {
        let bound = &mut self.textures[slot];
        if bound.as_ref() != texture {
            *bound = texture.cloned();
            self.has_textures = self.textures.iter().any(|(_, t)| t.is_some());
            self.upload_dirty = true;
            self.bindings_epoch += 1;
        }
    }

    /// Samples the texture at its program's texture slot `slot` with
    /// `state`, or with the texture's own state with `None`.
    pub(crate) fn set_sampler(&mut self, slot: TextureSlot, state: Option<SamplerState>) {
        if self.samplers[slot] != state {
            self.samplers[slot] = state;
            self.bindings_epoch += 1;
        }
    }

    /// Replaces the indexes and the ranges drawn of them.
    pub(crate) fn replace_indexes(&mut self, indexes: DrawIndexes, ranges: Vec<DrawRange>) {
        if let DrawIndexes::Own(_) = self.indexes {
            self.geometry = None;
        }
        self.indexes = indexes;
        self.ranges = ranges;
        self.uploaded_index_buffer = None;
        self.upload_dirty = true;
    }

    /// Culls faces as `cull_face_mode` says from the next draw on.
    pub(crate) fn set_cull_face_mode(&mut self, cull_face_mode: CullFaceMode) {
        if self.cull_face_mode != cull_face_mode {
            self.cull_face_mode = cull_face_mode;
            // The pipelines bake the culling in.
            self.pipelines.clear();
        }
    }

    pub(crate) fn reads_destination_alpha(&self) -> bool {
        use mln_gfx::types::ColorBlendFactorType::{DstAlpha, OneMinusDstAlpha, SrcAlphaSaturate};
        let blend = self.color_mode.blend_function;
        matches!(blend.src_factor(), DstAlpha | OneMinusDstAlpha | SrcAlphaSaturate)
            || matches!(blend.dst_factor(), DstAlpha | OneMinusDstAlpha)
    }

    /// Blends as `color_mode` says from the next draw on.
    pub(crate) fn set_color_mode(&mut self, color_mode: ColorMode) {
        if self.color_mode != color_mode {
            self.color_mode = color_mode;
            // The pipelines bake the blending in.
            self.pipelines.clear();
        }
    }

    /// Toggles `define` on the mesh's shader key, keeping the same program and
    /// attributes. Invalidates cached pipelines, geometry, and bindings only
    /// when the define's presence changes.
    pub(crate) fn set_shader_define(&mut self, define: Define, enabled: bool) {
        if !self.shader.set_define(define, enabled) {
            return;
        }
        self.shader_id = None;
        self.pipelines.clear();
        self.geometry = None;
        self.upload_dirty = true;
        self.bindings_epoch += 1;
    }
}

/// What a mesh is made of ([`Resources::mesh`]): `vertex_count` vertices
/// that its `vertices` bindings read, the attributes of each instance that
/// its `instances` bindings read, for a draw of instances, and the
/// primitives of `mode` that its `ranges` draw of `indexes`, drawn with
/// `shader` in `color_mode` and `cull_face_mode`, binding `textures`. An
/// attribute the shader reads that no binding has reads its default value.
///
/// [`Resources::mesh`]: crate::draw::Resources::mesh
#[derive(Clone)]
pub struct MeshDesc {
    pub shader: ShaderKey,
    pub color_mode: ColorMode,
    pub cull_face_mode: CullFaceMode,
    pub mode: DrawMode,
    pub vertices: Vec<VertexBinding>,
    pub vertex_count: usize,
    pub instances: Option<Vec<VertexBinding>>,
    pub indexes: IndexBuffer,
    pub ranges: Vec<DrawRange>,
    pub textures: Textures,
}

/// A handle of a mesh, the GPU objects of what a draw draws
/// (`DrawObjects`), which the context's store keeps while a clone of the
/// handle lasts (`Context::mesh`). A layer keeps its meshes' handles, in
/// its tile values or its own state, and the draws it pushes name them
/// ([`Group::push`]), so that the engine uploads and draws them after the
/// layer made its draws. Clones of a handle are the same mesh. A mesh
/// changes through the [`Resources`] that the methods here take.
///
/// [`Group::push`]: crate::draw::draws::Group::push
#[derive(Clone)]
pub struct Mesh {
    key: Shared<MeshKey>,
    id: SimpleIdentity,
    program: &'static Program,
}

impl Mesh {
    /// The mesh that `desc` describes, in `context`'s store.
    #[must_use]
    pub(crate) fn of(context: &mut Context, desc: MeshDesc) -> Self {
        let MeshDesc {
            shader,
            color_mode,
            cull_face_mode,
            mode,
            vertices,
            vertex_count,
            instances,
            indexes,
            ranges,
            textures,
        } = desc;
        let geometry = DrawGeometry {
            vertices: attributes_of(&vertices),
            vertex_count,
            mode,
            indexes: DrawIndexes::Shared(indexes),
            ranges,
            instances: instances.as_deref().map(attributes_of),
        };
        Mesh::new(context, shader, color_mode, cull_face_mode, geometry, textures)
    }

    /// The mesh of `geometry`, drawn with `shader` in `color_mode` and
    /// `cull_face_mode`, binding `textures`, in `context`'s store.
    #[must_use]
    pub(crate) fn new(
        context: &mut Context,
        shader: ShaderKey,
        color_mode: ColorMode,
        cull_face_mode: CullFaceMode,
        geometry: DrawGeometry,
        textures: Textures,
    ) -> Self {
        let mut objects = DrawObjects::new(shader, color_mode, cull_face_mode, geometry, textures);
        let (id, program) = (objects.id, objects.program());
        let key = context.add_mesh_with(|key| {
            objects.handle = key.downgrade();
            objects
        });
        Mesh { key, id, program }
    }

    /// The handle of the mesh's entry in the context's store.
    pub(crate) fn key(&self) -> &Shared<MeshKey> {
        &self.key
    }

    /// The place of the mesh among the meshes, by when they were made, as a
    /// draw's order ([`Draw::order`](crate::draw::draws::Draw::order)).
    #[must_use]
    pub fn seq(&self) -> i64 {
        self.id.get() as i64
    }

    /// The program the mesh draws with.
    #[must_use]
    pub fn program(&self) -> &'static Program {
        self.program
    }

    /// Runs `f` with the mesh's objects, taken out of `context`'s store
    /// while it runs, and the context; `None` without them.
    pub(crate) fn update<R>(
        &self,
        context: &mut Context,
        f: impl FnOnce(&mut DrawObjects, &mut Context) -> R,
    ) -> Option<R> {
        let mut objects = context.take_mesh(self)?;
        let result = f(&mut objects, context);
        context.put_mesh(self, objects);
        Some(result)
    }

    /// See `DrawObjects::upload`.
    pub(crate) fn upload(&self, gpu: &mut dyn Gpu, context: &mut Context) {
        if context.mesh(self).is_some_and(|objects| {
            objects.is_upload_clean(context.dynamic_upload_epoch(), context.static_upload_epoch())
        }) {
            return;
        }
        self.update(context, |objects, context| objects.upload(gpu, context));
    }

    /// See [`DrawObjects::vertex_attributes_mut`].
    pub(crate) fn vertex_attributes_mut<'c>(&self, context: &'c mut Context) -> Option<&'c mut VertexAttributeArray> {
        context.mesh_mut(self).map(DrawObjects::vertex_attributes_mut)
    }

    /// Makes `bindings` what the mesh reads its vertices from, in place of
    /// what it read; the next upload binds them.
    pub fn set_vertices<'b>(&self, res: &mut Resources<'_>, bindings: impl IntoIterator<Item = &'b VertexBinding>) {
        if let Some(attrs) = self.vertex_attributes_mut(res.context) {
            replace_attributes(attrs, bindings);
        }
    }

    /// Binds `binding`'s vertex attributes on the mesh without replacing
    /// unrelated attributes; the next upload binds them.
    pub fn bind_vertices(&self, res: &mut Resources<'_>, binding: &VertexBinding) {
        if let Some(attrs) = self.vertex_attributes_mut(res.context) {
            binding.bind(attrs);
        }
    }

    /// Makes `paint`, the vertices of a layer's data-driven paint values
    /// ([`PaintAttributes`](crate::layer::binders::PaintAttributes)), what
    /// the mesh reads the attributes of its layout from: of its instances,
    /// for a draw of instances, else of its vertices. The next upload binds
    /// them.
    pub fn set_paint(&self, res: &mut Resources<'_>, paint: &VertexBinding) {
        if let Some(objects) = res.context.mesh_mut(self) {
            paint.bind(objects.paint_attributes_mut());
        }
    }

    /// See `DrawObjects::read_as_storage`.
    pub fn read_as_storage(&self, res: &mut Resources<'_>, id: VerticesBinding, vertices: Option<VertexBuffer>) {
        if !res.caps().binds_vertex_buffers() {
            return;
        }
        if let Some(objects) = res.context.mesh_mut(self) {
            objects.read_as_storage(id, vertices);
        }
    }

    /// See `DrawObjects::storage_buffer`.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn storage_buffer(&self, context: &Context, id: VerticesBinding) -> Option<BufferId> {
        context.mesh(self)?.storage_buffer(id)
    }

    /// See `DrawObjects::has_instances`.
    #[must_use]
    pub fn has_instances(&self, res: &Resources<'_>) -> bool {
        res.context.mesh(self).is_some_and(DrawObjects::has_instances)
    }

    /// See `DrawObjects::texture`.
    #[must_use]
    pub fn texture<'r>(&self, res: &'r Resources<'_>, slot: TextureSlot) -> Option<&'r Texture> {
        res.context.mesh(self)?.texture(slot)
    }

    /// See `DrawObjects::set_texture`.
    pub fn set_texture(&self, res: &mut Resources<'_>, slot: TextureSlot, texture: Option<&Texture>) {
        if let Some(objects) = res.context.mesh_mut(self) {
            objects.set_texture(slot, texture);
        }
    }

    /// See `DrawObjects::set_sampler`.
    pub fn set_sampler(&self, res: &mut Resources<'_>, slot: TextureSlot, state: Option<SamplerState>) {
        if let Some(objects) = res.context.mesh_mut(self) {
            objects.set_sampler(slot, state);
        }
    }

    /// Replaces the mesh's indexes and the ranges drawn of them.
    pub fn replace_indexes(&self, res: &mut Resources<'_>, indexes: IndexBuffer, ranges: Vec<DrawRange>) {
        if let Some(objects) = res.context.mesh_mut(self) {
            objects.replace_indexes(DrawIndexes::Shared(indexes), ranges);
        }
    }

    /// See `DrawObjects::set_cull_face_mode`.
    pub fn set_cull_face_mode(&self, res: &mut Resources<'_>, cull_face_mode: CullFaceMode) {
        if let Some(objects) = res.context.mesh_mut(self) {
            objects.set_cull_face_mode(cull_face_mode);
        }
    }

    /// See `DrawObjects::set_color_mode`.
    pub fn set_color_mode(&self, res: &mut Resources<'_>, color_mode: ColorMode) {
        if let Some(objects) = res.context.mesh_mut(self) {
            objects.set_color_mode(color_mode);
        }
    }

    /// See `DrawObjects::set_shader_define`.
    pub fn set_shader_define(&self, res: &mut Resources<'_>, define: Define, enabled: bool) {
        if let Some(objects) = res.context.mesh_mut(self) {
            objects.set_shader_define(define, enabled);
        }
    }
}

/// The slots of the textures `program` samples.
fn sampled_slots(program: &Program) -> impl Iterator<Item = TextureSlot> + use<> {
    TextureSlot::all().zip(program.textures).filter(|(_, texture)| !texture.is_unused()).map(|(slot, _)| slot)
}

/// The ranges of `ranges` that `selection` selects, all of them for none: a
/// selection past the ranges selects none of them.
fn selected<'a>(ranges: &'a [DrawRange], selection: Option<&Range<usize>>) -> &'a [DrawRange] {
    match selection {
        Some(selection) => ranges.get(selection.clone()).unwrap_or_default(),
        None => ranges,
    }
}

#[cold]
fn resolve_segment_geometry(
    geometries: &mut SmallVec<[SegmentGeometry; 1]>,
    gpu: &mut dyn Gpu,
    context: &Context,
    parts: GeometryParts<'_>,
    start: usize,
) -> Result<GeometryId, GpuError> {
    if let Some((_, geometry)) = geometries.iter().find(|(at, _)| *at == start) {
        return Ok(geometry.id());
    }
    let geometry = segment_geometry(gpu, context, parts, start)?;
    let id = geometry.id();
    geometries.push((start, geometry));
    Ok(id)
}

fn fixed_state(
    primitive: mln_gfx::gfx_types::DrawModeType,
    variant: PipelineVariant,
    color_mode: &ColorMode,
    cull: CullFaceMode,
) -> FixedState {
    FixedState {
        primitive,
        cull,
        blend: color_mode.blend_function,
        color_mask: color_mode.mask,
        depth: variant.depth,
        stencil: variant.stencil,
    }
}

/// The vertex buffers of a draw's attribute and instance bindings, which
/// hold an attribute for each of those the shader reads, in the program's
/// order.
/// Attributes that read one buffer with one stride from one offset share a
/// slot; attributes of a buffer at different vertex offsets (a fill
/// extrusion wall's outline vertex and the next one) read it through slots
/// of their own, since an attribute's offset must stay within the stride.
fn vertex_slots(
    program: &Program,
    attributes: &AttributeBindingArray,
    instances: &AttributeBindingArray,
) -> Vec<VertexSlot> {
    let mut slots: Vec<VertexSlot> = Vec::new();
    for (bindings, step) in [(attributes, VertexStep::Vertex), (instances, VertexStep::Instance)] {
        let (count, first) = match step {
            VertexStep::Vertex => (program.attributes.len(), 0),
            VertexStep::Instance => (program.instance_attributes.len(), program.attributes.len()),
        };
        for (index, binding) in bindings.iter().enumerate().take(count) {
            let Some(binding) = binding else { continue };
            let buffer = &binding.buffer;
            let offset = u64::from(binding.vertex_offset) * u64::from(binding.vertex_stride);
            let attribute = GpuVertexAttribute {
                location: (first + index) as u32,
                format: binding.attribute.data_type,
                offset: binding.attribute.offset,
            };
            let shared = slots.iter_mut().find(|slot| {
                slot.buffer == *buffer
                    && slot.layout.stride == binding.vertex_stride
                    && slot.layout.step == step
                    && slot.offset == offset
            });
            match shared {
                Some(slot) => slot.layout.attributes.push(attribute),
                None => slots.push(VertexSlot {
                    buffer: *buffer,
                    held: binding.held.clone(),
                    offset,
                    layout: VertexBufferLayout { stride: binding.vertex_stride, step, attributes: vec![attribute] },
                }),
            }
        }
    }
    if slots.len() > MAX_VERTEX_BUFFERS {
        slots.truncate(MAX_VERTEX_BUFFERS);
    }
    slots
}

#[cfg(test)]
mod tests {
    use super::segment_start;

    #[test]
    fn a_base_vertex_within_u16_draws_from_the_shared_geometry() {
        assert_eq!(segment_start(0).unwrap(), (0, 0));
        assert_eq!(segment_start(4).unwrap(), (0, 4));
        assert_eq!(segment_start(65_535).unwrap(), (0, u16::MAX));
    }

    #[test]
    fn a_base_vertex_past_u16_starts_its_own_geometry() {
        assert_eq!(segment_start(65_536).unwrap(), (65_536, 0));
        assert_eq!(segment_start(i32::MAX).unwrap(), (i32::MAX as usize, 0));
    }

    #[test]
    fn a_negative_base_vertex_is_invalid() {
        assert!(matches!(segment_start(-1), Err(ref e) if matches!(e.kind(), mln_gfx::gpu::GpuErrorKind::Invalid(_))));
        assert!(
            matches!(segment_start(i32::MIN), Err(ref e) if matches!(e.kind(), mln_gfx::gpu::GpuErrorKind::Invalid(_)))
        );
    }
}
