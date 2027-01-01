//! What the renderer keeps over its backend's `Gpu`: its caps, the caches
//! its draws share, among them the keys of the programs' variants, the
//! stores of the textures, indexes and vertices they share, the buffers
//! every draw binds, and the device that makes its
//! buffers and textures, with the rendering stats and the queue of what it
//! dropped. The renderer owns it, and lends it
//! to a frame's encode, which changes it through `&mut`. The context holds
//! no `Gpu`: each call that makes, writes or destroys a resource takes the
//! one the renderer was made for.

use std::rc::Rc;

use mln_gfx::Size;
use mln_gfx::gfx_types::AttributeDataType;
use mln_gfx::gpu::{
    BufferId, BufferUsage, Caps, CompileJob, Gpu, GpuError, PipelineId, PipelineKey, ResourceId, SamplerId, ShaderId,
    ShaderKey, TextureId,
};
use mln_gfx::projection_variant::ProjectionVariant;
use mln_gfx::rendering_stats::RenderingStats;
use mln_gfx::shaders::bindings::BlockBinding;
use mln_gfx::shaders::program::{Program, PropertySet};
use mln_gfx::texture2d::SamplerState;
use mln_gfx::types::TextureChannelDataType;
use mln_style::hash::{HashMap, HashSet};

use crate::draw::after_gpu::AfterGpuQueue;
use crate::draw::buffer::{self, Buffer};
use crate::draw::indexes::{IndexBuffer, Indexes};
use crate::draw::objects::{DrawObjects, Mesh};
use crate::draw::owned::{Held, Owned};
use crate::draw::release::{Release, destroy_order};
use crate::draw::resources::{Device, SharedGpuTexture};
use crate::draw::store::{IndexesKey, MeshKey, Shared, Store, StoreKey, TargetKey, Texture, TextureKey, WeakShared};
use crate::draw::target::{Target, TargetObjects};
use crate::draw::texture2d::{Texture2D, TextureMut};
use crate::draw::uniform_buffer::UniformBufferArray;
use crate::draw::vertex_attribute::Uniforms;
use crate::draw::vertices::{VertexBuffer, VertexStore, Vertices};
use crate::log_target;

/// Monotonic epochs tracking external mutations to shared GPU resources in
/// [`Context`] so meshes can skip redundant per-frame upload and bind-group
/// validation work.
pub(crate) struct ResourceEpochs {
    /// Bumped when any dynamic vertex or index buffer becomes dirty, after a
    /// failed submission (`write_dynamic_vertices_again`), or whenever
    /// `static_upload` bumps.
    dynamic_upload: u64,
    /// Bumped when a non-dynamic vertex buffer is updated or an existing
    /// texture receives a pending image/texels upload.
    static_upload: u64,
    /// Bumped whenever an existing texture's GPU handle, sampler state, or
    /// pending image changes so cached mesh bind groups revalidate textures.
    texture_binding: u64,
}

impl Default for ResourceEpochs {
    fn default() -> Self {
        Self { dynamic_upload: 1, static_upload: 1, texture_binding: 1 }
    }
}

impl ResourceEpochs {
    pub(crate) fn bump_dynamic_upload(&mut self) {
        self.dynamic_upload = self.dynamic_upload.wrapping_add(1);
    }

    pub(crate) fn bump_static_upload(&mut self) {
        self.static_upload = self.static_upload.wrapping_add(1);
        self.dynamic_upload = self.dynamic_upload.wrapping_add(1);
    }

    pub(crate) fn bump_texture_binding(&mut self) {
        self.texture_binding = self.texture_binding.wrapping_add(1);
    }
}

/// What the renderer draws with: its device, and the stores of the
/// textures, vertices, indexes, meshes and targets that draws share, which
/// the GPU objects of each are made from and released with.
pub struct Context {
    style_textures: HashMap<String, style_textures::Sample>,
    device: Device,
    caps: Caps,
    epochs: ResourceEpochs,
    global_uniform_buffers: UniformBufferArray,
    /// The sampler of each state a texture is sampled with.
    samplers: HashMap<SamplerState, SamplerId>,
    /// The shader of each key a draw used.
    shaders: HashMap<ShaderKey, ShaderId>,
    /// The keys whose compiles [`prepare_shaders`](Self::prepare_shaders)
    /// started, until [`release_shaders`](Self::release_shaders).
    prepared: HashSet<ShaderKey>,
    /// Why the shader of each key that the backend refused to build failed,
    /// until [`forget_failed_builds`](Self::forget_failed_builds).
    failed_shaders: HashMap<ShaderKey, GpuError>,
    /// The pipeline of each key a draw used.
    pipelines: HashMap<PipelineKey, PipelineId>,
    /// The keys whose compiles [`prepare_pipeline`](Self::prepare_pipeline)
    /// started, until [`release_shaders`](Self::release_shaders).
    prepared_pipelines: HashSet<PipelineKey>,
    /// Why the pipeline of each key that the backend refused to build
    /// failed, until [`forget_failed_builds`](Self::forget_failed_builds).
    failed_pipelines: HashMap<PipelineKey, GpuError>,
    /// The buffers of default attribute values, one per format, with the
    /// vertex count each covers.
    default_vertex_buffers: HashMap<AttributeDataType, (usize, Rc<Buffer>)>,
    /// The renderer's textures, which their owners and the draws that bind
    /// them hold as [`Texture`]s.
    textures: Store<TextureKey, Texture2D>,
    /// The indexes that draws share, which they hold as [`IndexBuffer`].
    indexes: Store<IndexesKey, Indexes>,
    /// [`quad_indexes`](Self::quad_indexes), while a draw holds them.
    quad_indexes: WeakShared<IndexesKey>,
    /// The meshes, which their layers and the draws of them hold as
    /// [`Mesh`]es; `None` while one draws or uploads.
    meshes: Store<MeshKey, Option<Box<DrawObjects>>>,
    /// The layers' render targets, which they hold as [`Target`]s.
    targets: Store<TargetKey, TargetObjects>,
    /// The targets whose draws the frame wrote, until it ends
    /// ([`end_targets`](Self::end_targets)).
    frame_targets: Vec<Target>,
    /// The vertices that draws share, which they hold as [`VertexBuffer`].
    vertices: VertexStore,
    /// What a [`destroy_released`](Self::destroy_released) takes from the
    /// queue, and what it destroys, kept for their storage.
    releases: Vec<Release>,
    doomed: Vec<ResourceId>,
    /// Whether [`tear_down`](Self::tear_down) destroyed what the context
    /// made.
    torn_down: bool,
    /// The work that waits for the GPU, which [`Lent`](crate::draw::Lent)
    /// gives layers a handle to.
    after_gpu: AfterGpuQueue,
}

impl Context {
    /// The renderer's state over a `Gpu` of `caps`.
    #[must_use]
    pub(crate) fn new(caps: Caps) -> Context {
        Context {
            device: Device::default(),
            caps,
            epochs: ResourceEpochs::default(),
            global_uniform_buffers: UniformBufferArray::default(),
            samplers: HashMap::default(),
            shaders: HashMap::default(),
            prepared: HashSet::default(),
            failed_shaders: HashMap::default(),
            pipelines: HashMap::default(),
            prepared_pipelines: HashSet::default(),
            failed_pipelines: HashMap::default(),
            default_vertex_buffers: HashMap::default(),
            textures: Store::default(),
            style_textures: HashMap::default(),
            indexes: Store::default(),
            quad_indexes: WeakShared::default(),
            meshes: Store::default(),
            targets: Store::default(),
            frame_targets: Vec::new(),
            vertices: VertexStore::default(),
            releases: Vec::new(),
            doomed: Vec::new(),
            torn_down: false,
            after_gpu: AfterGpuQueue::new(),
        }
    }

    /// The work that waits for the GPU.
    pub(crate) fn after_gpu(&self) -> &AfterGpuQueue {
        &self.after_gpu
    }

    /// What the renderer makes its buffers and textures with.
    pub(crate) fn device(&mut self) -> &mut Device {
        &mut self.device
    }

    /// Whether a GPU operation of the current frame failed.
    #[must_use]
    pub(crate) fn device_failed(&self) -> bool {
        self.device.failed()
    }

    /// What the backend's device allows, and how the renderer draws on it.
    #[must_use]
    pub(crate) fn caps(&self) -> &Caps {
        &self.caps
    }

    /// Epoch bumped when any dynamic buffer or shared uploadable resource changes.
    #[inline]
    #[must_use]
    pub(crate) fn dynamic_upload_epoch(&self) -> u64 {
        self.epochs.dynamic_upload
    }

    /// Epoch bumped only when a static vertex buffer or existing texture's
    /// pending image changes.
    #[inline]
    #[must_use]
    pub(crate) fn static_upload_epoch(&self) -> u64 {
        self.epochs.static_upload
    }

    /// Epoch bumped whenever an existing texture's GPU handle, sampler, or
    /// pending image changes.
    #[inline]
    #[must_use]
    pub(crate) fn texture_binding_epoch(&self) -> u64 {
        self.epochs.texture_binding
    }

    /// The channel type of a render target's color texture, which draws
    /// draw into and then sample, for one asked for of `kind`: unsigned
    /// bytes for half floats where the `Gpu` can't draw into them.
    pub(crate) fn render_target_type(&self, kind: TextureChannelDataType) -> TextureChannelDataType {
        if kind == TextureChannelDataType::HalfFloat && !self.caps.half_float_render_targets {
            TextureChannelDataType::UnsignedByte
        } else {
            kind
        }
    }

    /// Bindings or geometry `id` of the context's `Gpu`, made of `held`,
    /// which the context destroys once the returned value drops, before
    /// what they were made of.
    pub(crate) fn own<T: Copy + Into<ResourceId>>(&self, id: T, held: Vec<Held>) -> Owned<T> {
        Owned::new(id, held, &self.device.queue)
    }

    /// The rendering stats, to count what the renderer makes and does.
    pub(crate) fn rendering_stats(&mut self) -> &mut RenderingStats {
        &mut self.device.stats
    }

    /// Logs `message`, why something of the frame being encoded failed on
    /// the GPU, and keeps it as the frame's failure unless one came first
    /// (`Device::fail`).
    pub(crate) fn fail(&mut self, message: String) {
        self.device.fail(message);
    }

    /// The rendering stats now. What the renderer released counts until the
    /// next [`destroy_released`](Self::destroy_released) destroys it.
    pub(crate) fn stats(&self) -> RenderingStats {
        self.device.stats.clone()
    }

    /// Destroys the resources the renderer dropped, first taking the store
    /// entries whose last handles dropped out of their stores, and the
    /// buffers and textures out of the rendering stats. Bindings and
    /// geometry go before the buffers and textures they were made of. What
    /// dropped keeps its GPU memory until then. Not while a pass is open on
    /// `gpu`.
    pub(crate) fn destroy_released(&mut self, gpu: &mut dyn Gpu) {
        let Context { device, textures, indexes, vertices, meshes, targets, releases, doomed, .. } = self;
        loop {
            device.queue.take_into(releases);
            if releases.is_empty() {
                break;
            }
            for release in releases.drain(..) {
                match release {
                    Release::Resource(resource) => doomed.push(resource),
                    Release::Entry(StoreKey::Texture(key)) => drop(textures.remove(key)),
                    Release::Entry(StoreKey::Indexes(key)) => drop(indexes.remove(key)),
                    Release::Entry(StoreKey::Vertices(key)) => drop(vertices.remove(key)),
                    Release::Entry(StoreKey::Mesh(key)) => drop(meshes.remove(key)),
                    Release::Entry(StoreKey::Target(key)) => drop(targets.remove(key)),
                    Release::Buffer(id, usage, allocated) => {
                        buffer::count(&mut device.stats, usage, allocated, -1);
                        doomed.push(id.into());
                    }
                    Release::Texture(id, bytes) => {
                        device.stats.num_active_textures -= 1;
                        device.stats.mem_textures = device.stats.mem_textures.saturating_sub(bytes);
                        doomed.push(id.into());
                    }
                }
            }
        }
        if doomed.is_empty() {
            return;
        }
        doomed.sort_unstable_by_key(destroy_order);
        for resource in doomed.drain(..) {
            if let Err(error) = gpu.destroy(resource) {
                tracing::error!(target: log_target::RENDER, resource = ?resource, error = %error, "Destroying a GPU resource failed");
                debug_assert!(false, "destroying {resource:?} failed: {error}");
            }
        }
    }

    /// Keeps `indexes` for the draws that share them, while a clone of the
    /// returned handle lasts.
    pub(crate) fn add_indexes(&mut self, indexes: Indexes) -> IndexBuffer {
        self.indexes.add(indexes, &self.device.queue)
    }

    /// Keeps the objects that `make` makes, given the handle of their
    /// entry, while a clone of the returned handle lasts.
    pub(crate) fn add_mesh_with(&mut self, make: impl FnOnce(&Shared<MeshKey>) -> DrawObjects) -> Shared<MeshKey> {
        let key = self.meshes.add(None, &self.device.queue);
        let objects = make(&key);
        if let Some(slot) = self.meshes.get_mut(&key) {
            *slot = Some(Box::new(objects));
        }
        key
    }

    /// The objects of `mesh`.
    #[must_use]
    pub(crate) fn mesh(&self, mesh: &Mesh) -> Option<&DrawObjects> {
        self.meshes.get(mesh.key())?.as_deref()
    }

    /// The objects of `mesh`, to change.
    pub(crate) fn mesh_mut(&mut self, mesh: &Mesh) -> Option<&mut DrawObjects> {
        self.meshes.get_mut(mesh.key())?.as_deref_mut()
    }

    /// Takes out the objects of `mesh`, to draw or upload them with the
    /// context, until [`put_mesh`](Self::put_mesh) puts them back.
    pub(crate) fn take_mesh(&mut self, mesh: &Mesh) -> Option<Box<DrawObjects>> {
        self.meshes.get_mut(mesh.key())?.take()
    }

    /// Puts back the objects of `mesh` that [`take_mesh`](Self::take_mesh)
    /// took out.
    pub(crate) fn put_mesh(&mut self, mesh: &Mesh, objects: Box<DrawObjects>) {
        if let Some(slot) = self.meshes.get_mut(mesh.key()) {
            *slot = Some(objects);
        }
    }

    /// Keeps `objects` of a render target, while a clone of the returned
    /// handle lasts.
    pub(crate) fn add_target(&mut self, objects: TargetObjects) -> Shared<TargetKey> {
        self.targets.add(objects, &self.device.queue)
    }

    /// What the context keeps of `target`.
    pub(crate) fn target(&self, target: &Target) -> Option<&TargetObjects> {
        self.targets.get(target.key())
    }

    /// What the context keeps of `target`, to change.
    pub(crate) fn target_mut(&mut self, target: &Target) -> Option<&mut TargetObjects> {
        self.targets.get_mut(target.key())
    }

    /// Records that the frame wrote the draws into `target`, which holds
    /// what they draw from now on, unless the frame doesn't draw them
    /// ([`end_targets`](Self::end_targets)).
    pub(crate) fn declare_target(&mut self, target: &Target) {
        if let Some(objects) = self.targets.get_mut(target.key()) {
            objects.declare();
            self.frame_targets.push(target.clone());
        }
    }

    /// Ends the frame's draws into the targets it wrote them for: a target
    /// that the frame drew holds what it drew if `submitted`, the frame's
    /// work reached the GPU, and one that it didn't draw holds nothing.
    pub(crate) fn end_targets(&mut self, submitted: bool) {
        for target in self.frame_targets.drain(..) {
            if let Some(objects) = self.targets.get_mut(target.key()) {
                objects.end(submitted);
            }
        }
    }

    /// The indexes of as many quads as 16-bit indexes reach, four vertices
    /// apart, two triangles each, which the draws that draw such quads
    /// share: they stay in the store while a draw holds them.
    pub(crate) fn quad_indexes(&mut self) -> IndexBuffer {
        let held = self.quad_indexes.upgrade();
        let indexes = held.unwrap_or_else(|| {
            self.add_indexes(Indexes::new(crate::render::static_data::RenderStaticData::quads_indices()))
        });
        self.quad_indexes = indexes.downgrade();
        indexes
    }

    /// The indexes of `handle`.
    pub(crate) fn indexes(&self, handle: &IndexBuffer) -> Option<&Indexes> {
        self.indexes.get(handle)
    }

    /// Replaces dynamic indexes of `handle` in place when `data` fits.
    pub(crate) fn update_indexes(&mut self, handle: &IndexBuffer, data: &[u16]) -> bool {
        let Context { indexes, epochs, .. } = self;
        indexes.get_mut(handle).is_some_and(|indexes| {
            let ok = indexes.update(data);
            if ok && indexes.needs_upload() {
                epochs.bump_dynamic_upload();
            }
            ok
        })
    }

    /// Writes the indexes of `handle` to a buffer, unless they have one.
    pub(crate) fn upload_indexes(&mut self, gpu: &mut dyn Gpu, handle: &IndexBuffer) -> Result<(), GpuError> {
        let Context { device, indexes, .. } = self;
        indexes.get_mut(handle).ok_or_else(|| GpuError::unknown_id("indexes"))?.upload(gpu, device)
    }

    /// Keeps `vertices` for the draws that share them, while a clone of the
    /// returned handle lasts.
    pub(crate) fn add_vertices<V: bytemuck::Pod>(&mut self, vertices: Vec<V>) -> VertexBuffer {
        self.vertices.add(vertices, &self.device.queue)
    }

    /// Keeps a copy of `vertices`, as [`add_vertices`](Self::add_vertices)
    /// does, as dynamic vertices, which the holder of the returned handle
    /// updates ([`update_vertices`](Self::update_vertices)), and whose
    /// storage stays across uploads for the next update to fill.
    pub(crate) fn add_dynamic_vertices<V: bytemuck::Pod>(&mut self, vertices: &[V]) -> VertexBuffer {
        self.vertices.add_dynamic(vertices, &self.device.queue)
    }

    /// Keeps the vertices of the type `V` in the JS array `bytes`, as
    /// [`add_vertices`](Self::add_vertices) does.
    #[cfg(target_family = "wasm")]
    pub(crate) fn add_host_vertices<V: bytemuck::Pod>(
        &mut self,
        bytes: mln_wire::host_bytes::HostBytes,
    ) -> VertexBuffer {
        self.vertices.add_host::<V>(bytes, &self.device.queue)
    }

    /// The vertices of `shared`.
    #[must_use]
    pub(crate) fn vertices(&self, shared: &VertexBuffer) -> Option<&Vertices> {
        self.vertices.get(shared)
    }

    /// Whether the store has the vertices `key`.
    #[cfg(test)]
    pub(crate) fn has_vertices(&self, key: crate::draw::store::VerticesKey) -> bool {
        self.vertices.contains(key)
    }

    /// Replaces the vertices of `buffer` with a copy of `data`, as many,
    /// which the next upload writes over their buffer's. Returns false,
    /// leaving them be, for another number of vertices.
    pub(crate) fn update_vertices<V: bytemuck::Pod>(&mut self, buffer: &VertexBuffer, data: &[V]) -> bool {
        let (ok, became_dirty, was_dynamic) = self.vertices.update(buffer, data);
        if became_dirty {
            if was_dynamic {
                self.epochs.bump_dynamic_upload();
            } else {
                self.epochs.bump_static_upload();
            }
        }
        ok
    }

    /// Makes the next uploads of dynamic vertices write all of them, after
    /// a submission that failed, as [`VertexStore::write_dynamic_again`]
    /// says.
    ///
    /// [`VertexStore::write_dynamic_again`]: crate::draw::vertices::VertexStore::write_dynamic_again
    pub(crate) fn write_dynamic_vertices_again(&mut self) {
        self.vertices.write_dynamic_again();
        self.indexes.values_mut().for_each(Indexes::write_all_again);
        self.device.invalidate_uniform_writes();
        self.epochs.bump_dynamic_upload();
    }

    /// The buffer of the vertices of `shared`, made of them by their first
    /// upload and written over after an update, as `Vertices::upload`
    /// says.
    pub(crate) fn upload_vertices(
        &mut self,
        gpu: &mut dyn Gpu,
        shared: &VertexBuffer,
    ) -> Result<Option<BufferId>, GpuError> {
        self.vertices.upload(gpu, &mut self.device, shared)
    }

    /// A texture that `setup` sets up, without a size, made by its first
    /// upload or `create_texture`, which the context keeps while a clone of
    /// the returned handle lasts.
    pub(crate) fn add_texture_with(&mut self, setup: impl FnOnce(&mut TextureMut<'_>)) -> Texture {
        let mut texture = Texture2D::new();
        setup(&mut TextureMut::new(&mut texture, None));
        self.textures.add(texture, &self.device.queue)
    }

    /// The texture of `handle`.
    #[must_use]
    pub(crate) fn texture(&self, handle: &Texture) -> Option<&Texture2D> {
        self.textures.get(handle)
    }

    /// The texture of `handle`, to set up.
    pub(crate) fn texture_mut(&mut self, handle: &Texture) -> Option<TextureMut<'_>> {
        let Context { textures, epochs, .. } = self;
        Some(TextureMut::new(textures.get_mut(handle)?, Some(epochs)))
    }

    /// Runs `f` on the texture of `handle`, bumping the texture binding epoch
    /// if its underlying GPU texture handle changed.
    fn with_texture_entry<R>(
        &mut self,
        handle: &Texture,
        f: impl FnOnce(&mut Texture2D, &mut Device) -> Result<R, GpuError>,
    ) -> Result<R, GpuError> {
        let Context { device, textures, epochs, .. } = self;
        let texture = textures.get_mut(handle).ok_or_else(|| GpuError::unknown_id("texture"))?;
        let before = texture.gpu_texture().map(|t| t.id());
        let result = f(texture, device);
        if texture.gpu_texture().map(|t| t.id()) != before {
            epochs.bump_texture_binding();
        }
        result
    }

    /// Makes the backend's texture of `handle`'s size and format, unless it
    /// is made. Fails for an empty size.
    pub(crate) fn create_texture(&mut self, gpu: &mut dyn Gpu, handle: &Texture) -> Result<TextureId, GpuError> {
        self.with_texture_entry(handle, |texture, device| texture.create(gpu, device))
    }

    /// Writes `data`, the texels of a texture of `size` in rows from the top,
    /// to the whole texture of `handle`, first making it of that size. Empty
    /// `data` leaves the texels unspecified, and an empty size makes no
    /// texture.
    pub(crate) fn upload_texture_data(
        &mut self,
        gpu: &mut dyn Gpu,
        handle: &Texture,
        data: &[u8],
        size: Size,
    ) -> Result<(), GpuError> {
        self.with_texture_entry(handle, |texture, device| texture.upload_data(gpu, device, data, size))
    }

    /// Writes `data`, the texels of a region of `size` in rows from the top,
    /// at `x`, `y` of the texture of `handle`, first making it.
    pub(crate) fn upload_texture_region(
        &mut self,
        gpu: &mut dyn Gpu,
        handle: &Texture,
        data: &[u8],
        size: Size,
        x: u32,
        y: u32,
    ) -> Result<(), GpuError> {
        self.with_texture_entry(handle, |texture, device| texture.upload_sub_region(gpu, device, data, size, x, y))
    }

    /// Fills the mip levels below the first of the texture of `handle`,
    /// which is made mipmapped, from what the work recorded so far leaves in
    /// the first. Fails while a pass is open and for a texture not made.
    pub(crate) fn generate_mipmaps(&mut self, gpu: &mut dyn Gpu, handle: &Texture) -> Result<(), GpuError> {
        let texture = self.gpu_texture(handle).ok_or_else(|| GpuError::unknown_id("texture"))?;
        gpu.generate_mipmaps(texture.id())
    }

    /// Writes the image the texture of `handle` was given, if any.
    pub(crate) fn upload_texture(&mut self, gpu: &mut dyn Gpu, handle: &Texture) -> Result<(), GpuError> {
        self.with_texture_entry(handle, |texture, device| {
            if !texture.has_image() {
                return Ok(());
            }
            texture.upload(gpu, device)
        })
    }

    /// What a draw binds of the texture of `handle`, through `gpu`: the
    /// texture, made and holding its image, and the sampler of `state`, or
    /// of the texture's state without one.
    pub(crate) fn texture_binding(
        &mut self,
        gpu: &mut dyn Gpu,
        handle: &Texture,
        state: Option<SamplerState>,
    ) -> Result<(TextureId, SamplerId), GpuError> {
        let Context { device, textures, samplers, epochs, .. } = self;
        let before = textures.get(handle).and_then(|t| t.gpu_texture().map(|g| g.id()));
        let bound = bind(textures, samplers, device, gpu, handle, state)?;
        if before != Some(bound.0) {
            epochs.bump_texture_binding();
        }
        Ok(bound)
    }

    /// The backend's texture of the texture of `handle`, once made, which
    /// bindings made of it hold.
    pub(crate) fn gpu_texture(&self, handle: &Texture) -> Option<&SharedGpuTexture> {
        self.textures.get(handle)?.gpu_texture()
    }

    /// The key of the variant of `program` that reads its properties of
    /// `uniforms` from their uniforms, for `projection`.
    #[expect(clippy::unused_self, reason = "a call on the context, as its other shader calls")]
    pub(crate) fn shader_key(
        &self,
        program: &'static Program,
        uniforms: Uniforms,
        projection: ProjectionVariant,
    ) -> ShaderKey {
        let uniforms = PropertySet::of(program, |property| uniforms.contains(property.name));
        ShaderKey::variant(program, projection, uniforms)
    }

    /// Starts compiling the shaders of `keys` that no draw made or was
    /// refused yet and no earlier call started, through `gpu`, which hands
    /// `spawn` the work it does off this thread ([`Gpu::prepare_shader`]):
    /// the draws that make them ([`shader`](Self::shader)) take what the
    /// work made.
    pub(crate) fn prepare_shaders(
        &mut self,
        gpu: &mut dyn Gpu,
        keys: impl IntoIterator<Item = ShaderKey>,
        spawn: &mut dyn FnMut(CompileJob),
    ) {
        for key in keys {
            let known = self.shaders.contains_key(&key) || self.failed_shaders.contains_key(&key);
            if known || self.prepared.contains(&key) {
                continue;
            }
            if let Some(job) = gpu.prepare_shader(&key) {
                spawn(job);
            }
            self.prepared.insert(key);
        }
    }

    /// The shader of `key`, made through `gpu` on first use. A shader that
    /// the backend refuses to build fails the same way at each later use,
    /// without another build, until
    /// [`forget_failed_builds`](Self::forget_failed_builds); one that fails
    /// for lack of memory is built again at the next use.
    pub(crate) fn shader(&mut self, gpu: &mut dyn Gpu, key: &ShaderKey) -> Result<ShaderId, GpuError> {
        if let Some(&shader) = self.shaders.get(key) {
            return Ok(shader);
        }
        if let Some(error) = self.failed_shaders.get(key) {
            return Err(error.clone());
        }
        let was_prepared = self.prepared.remove(key);
        if gpu.prepares_shaders() && !was_prepared {
            tracing::debug!(
                target: log_target::RENDER,
                program = key.program().name,
                defines = ?key.define_values(),
                "A draw compiles a shader that no layer prepared"
            );
        }
        let shader = gpu.create_shader(key).inspect_err(|error| {
            if refused(error) {
                self.failed_shaders.insert(key.clone(), error.clone());
            }
        })?;
        self.shaders.insert(key.clone(), shader);
        Ok(shader)
    }

    /// The buffers every draw binds, at the ids they bind at, which the
    /// context replaces only at its tear-down: the draws' bindings bind
    /// them.
    pub(crate) fn global_uniform_buffers(&self) -> &UniformBufferArray {
        &self.global_uniform_buffers
    }

    /// Writes `value` to the global uniform buffer `id`.
    pub(crate) fn write_global_uniform_buffer<T: bytemuck::Pod>(
        &mut self,
        gpu: &mut dyn Gpu,
        id: BlockBinding,
        value: &T,
    ) {
        let replaced = self.global_uniform_buffers.write_pod(gpu, id, value, &mut self.device);
        debug_assert!(!replaced, "the global uniform buffer {id} written with another type");
    }

    /// The sampler of `state`, made through `gpu` on first use.
    pub(crate) fn sampler(&mut self, gpu: &mut dyn Gpu, state: SamplerState) -> Result<SamplerId, GpuError> {
        sampler(&mut self.samplers, gpu, state)
    }

    /// Starts compiling the pipeline of `key`, unless a draw made it or was
    /// refused it, or an earlier call started it, through `gpu`, which hands
    /// `spawn` the work it does off this thread ([`Gpu::prepare_pipeline`]):
    /// the draw that makes it ([`pipeline`](Self::pipeline)) takes what the
    /// work made.
    /// Returns the pipeline id when a draw already made it.
    pub(crate) fn prepare_pipeline(
        &mut self,
        gpu: &mut dyn Gpu,
        key: PipelineKey,
        spawn: &mut dyn FnMut(CompileJob),
    ) -> Option<PipelineId> {
        if let Some(&pipeline) = self.pipelines.get(&key) {
            return Some(pipeline);
        }
        if self.prepared_pipelines.contains(&key) || self.failed_pipelines.contains_key(&key) {
            return None;
        }
        if let Some(job) = gpu.prepare_pipeline(&key.desc()) {
            spawn(job);
        }
        self.prepared_pipelines.insert(key);
        None
    }

    /// The pipeline of `key`, made through `gpu` on first use. A pipeline
    /// that the backend refuses to build fails the same way at each later
    /// use, without another build, until
    /// [`forget_failed_builds`](Self::forget_failed_builds); one that fails
    /// for lack of memory is built again at the next use.
    pub(crate) fn pipeline(&mut self, gpu: &mut dyn Gpu, key: &PipelineKey) -> Result<PipelineId, GpuError> {
        if let Some(&pipeline) = self.pipelines.get(key) {
            return Ok(pipeline);
        }
        if let Some(error) = self.failed_pipelines.get(key) {
            return Err(error.clone());
        }
        self.prepared_pipelines.remove(key);
        let pipeline = gpu.create_pipeline(&key.desc()).inspect_err(|error| {
            if refused(error) {
                self.failed_pipelines.insert(key.clone(), error.clone());
            }
        })?;
        self.pipelines.insert(key.clone(), pipeline);
        Ok(pipeline)
    }

    /// A vertex buffer of at least `vertex_count` default values of
    /// `format`, for an attribute a draw has no data for: zeros, or ones
    /// for `Float2` and `Float4`. The context keeps one per format, grown
    /// geometrically; geometry made of a replaced smaller one keeps it.
    pub(crate) fn default_vertex_buffer(
        &mut self,
        gpu: &mut dyn Gpu,
        format: AttributeDataType,
        vertex_count: usize,
    ) -> Result<Rc<Buffer>, GpuError> {
        let cached_count = match self.default_vertex_buffers.get(&format) {
            Some((count, buffer)) if *count >= vertex_count => return Ok(Rc::clone(buffer)),
            Some((count, _)) => *count,
            None => 0,
        };
        let count = vertex_count.max(2 * cached_count).max(1);
        let mut data = vec![0u8; format.stride() * count];
        if matches!(format, AttributeDataType::Float4 | AttributeDataType::Float2) {
            for value in data.as_chunks_mut::<4>().0 {
                value.copy_from_slice(&1.0f32.to_ne_bytes());
            }
        }
        let buffer = Rc::new(self.device.buffer(gpu, BufferUsage::Vertex, &data)?);
        self.default_vertex_buffers.insert(format, (count, Rc::clone(&buffer)));
        Ok(buffer)
    }
}

/// Whether a build that failed with `error` fails again on the same device:
/// any failure but running out of memory, which a later build may not.
fn refused(error: &GpuError) -> bool {
    !matches!(error.kind(), mln_gfx::gpu::GpuErrorKind::OutOfMemory(_))
}

/// What a draw binds of the texture of `handle` in `textures`, through
/// `gpu`: the texture, made through `device` and holding its image, and
/// the sampler in `samplers` of `state`, or of the texture's state without
/// one.
fn bind(
    textures: &mut Store<TextureKey, Texture2D>,
    samplers: &mut HashMap<SamplerState, SamplerId>,
    device: &mut Device,
    gpu: &mut dyn Gpu,
    handle: &Texture,
    state: Option<SamplerState>,
) -> Result<(TextureId, SamplerId), GpuError> {
    let texture = textures.get_mut(handle).ok_or_else(|| GpuError::unknown_id("texture"))?;
    let id = texture.bind(gpu, device)?;
    let sampler = if let Some(state) = state {
        sampler(samplers, gpu, state)?
    } else if let Some(sampler) = texture.sampler_id() {
        sampler
    } else {
        let sampler = sampler(samplers, gpu, texture.sampler())?;
        texture.set_sampler_id(sampler);
        sampler
    };
    Ok((id, sampler))
}

/// The sampler of `state` in `samplers`, made through `gpu` on first use.
fn sampler(
    samplers: &mut HashMap<SamplerState, SamplerId>,
    gpu: &mut dyn Gpu,
    state: SamplerState,
) -> Result<SamplerId, GpuError> {
    if let Some(&sampler) = samplers.get(&state) {
        return Ok(sampler);
    }
    let sampler = gpu.create_sampler(state)?;
    samplers.insert(state, sampler);
    Ok(sampler)
}

impl Context {
    /// Lets go of the shaders and pipelines the draws made, which the next
    /// [`destroy_released`](Self::destroy_released) destroys after the
    /// bindings and geometry released before it, and forgets those that
    /// the backend refused to build. Draws made later make new ones.
    pub(crate) fn release_shaders(&mut self) {
        self.prepared.clear();
        self.prepared_pipelines.clear();
        self.forget_failed_builds();
        let queue = &self.device.queue;
        for (_, pipeline) in self.pipelines.drain() {
            queue.push(Release::Resource(pipeline.into()));
        }
        for (_, shader) in self.shaders.drain() {
            queue.push(Release::Resource(shader.into()));
        }
    }

    /// Forgets the shaders and pipelines that the backend refused to build,
    /// so that the draws that use them build them again: a backend that
    /// can't tell running out of memory from a refusal, such as Metal, may
    /// build them once memory is freed.
    pub(crate) fn forget_failed_builds(&mut self) {
        self.failed_shaders.clear();
        self.failed_pipelines.clear();
    }

    /// Destroys what the context made and what the renderer released. What
    /// drops later still goes to the queue, and goes with the `Gpu`.
    pub(crate) fn tear_down(&mut self, gpu: &mut dyn Gpu) {
        self.global_uniform_buffers = UniformBufferArray::new();
        self.default_vertex_buffers.clear();
        // The meshes first, which hold what the other stores keep.
        self.meshes.clear();
        self.frame_targets.clear();
        self.targets.clear();
        self.textures.clear();
        self.indexes.clear();
        self.vertices.clear();
        self.release_shaders();
        let queue = &self.device.queue;
        for (_, sampler) in self.samplers.drain() {
            queue.push(Release::Resource(sampler.into()));
        }
        self.destroy_released(gpu);
        self.torn_down = true;
    }
}

impl Drop for Context {
    /// A context dropped without [`tear_down`](Context::tear_down) leaves
    /// what it made to the `Gpu`, which frees it when it drops, and logs
    /// that it did.
    fn drop(&mut self) {
        if !self.torn_down && !std::thread::panicking() {
            tracing::warn!(
                target: log_target::RENDER,
                "A renderer was dropped without its tear-down; its GPU objects stay until the backend goes"
            );
        }
    }
}

#[cfg(test)]
#[path = "context_test.rs"]
mod tests;

mod style_textures;
