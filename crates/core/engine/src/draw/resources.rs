//! What the renderer makes its buffers and textures with on its backend's
//! `Gpu`, with the rendering stats that count them and the queue that they
//! go to when they drop, and the handle a layer makes its meshes and
//! targets with ([`Resources`]).

use std::rc::Rc;

use mln_gfx::gpu::{
    BufferDesc, BufferUsage, Caps, Gpu, GpuError, ShaderKey, TextureDesc, TextureFormat, TextureId, TextureUsage,
};
use mln_gfx::projection_variant::ProjectionVariant;
use mln_gfx::rendering_stats::RenderingStats;
use mln_gfx::shaders::program::Program;
use mln_gfx::texture2d::SamplerState;
use mln_gfx::types::TextureChannelDataType;
use mln_gfx::{Rgba, Size};
use mln_style::bitmap::PremultipliedImage;

use crate::draw::buffer::{self, Buffer};
use crate::draw::context::Context;
use crate::draw::indexes::Indexes;
use crate::draw::objects::{Mesh, MeshDesc};
use crate::draw::release::{Release, ReleaseQueue};
use crate::draw::store::{IndexBuffer, Texture};
use crate::draw::target::Target;
use crate::draw::texture2d::Texture2D;
use crate::draw::vertex_attribute::Uniforms;
use crate::draw::vertices::VertexBuffer;
use crate::log_target;
use crate::tile_store::raster::RasterImage;

/// The renderer's GPU resources, as a layer's hooks make and read them: the
/// vertex and index buffers and the textures of its meshes, the meshes it
/// draws ([`mesh`](Self::mesh)), and the targets its draws draw into
/// ([`target`](Self::target)). What it makes stays while the layer keeps a
/// handle to it, and the buffers and textures while a mesh reads them.
pub struct Resources<'a> {
    pub(crate) gpu: &'a mut dyn Gpu,
    pub(crate) context: &'a mut Context,
}

impl<'a> Resources<'a> {
    pub(crate) fn new(gpu: &'a mut dyn Gpu, context: &'a mut Context) -> Self {
        Resources { gpu, context }
    }

    /// The mesh that `desc` describes.
    #[must_use]
    pub fn mesh(&mut self, desc: MeshDesc) -> Mesh {
        Mesh::of(self.context, desc)
    }

    /// A target of `size`, whose texture's channels are of `kind`, or of
    /// the type the backend draws into for it, and which clears to `clear`
    /// before its draws. Its texture is sampled linearly and clamped to its
    /// edges.
    #[must_use]
    pub fn target(&mut self, size: Size, kind: TextureChannelDataType, clear: Rgba) -> Target {
        Target::new(self.context, size, kind, clear)
    }

    /// A target of `size` and `format`, which clears to `clear` before its
    /// draws. Its texture is sampled linearly and clamped to its edges.
    #[must_use]
    pub fn target_with_format(&mut self, size: Size, format: TextureFormat, clear: Rgba) -> Target {
        Target::with_format(self.context, size, format, clear)
    }

    /// A buffer of a copy of `vertices`, which the first draw that reads it
    /// uploads.
    #[must_use]
    pub fn vertices<V: bytemuck::Pod>(&mut self, vertices: &[V]) -> VertexBuffer {
        self.context.add_vertices(vertices.to_vec())
    }

    /// A buffer of a copy of `vertices`, as [`vertices`](Self::vertices)
    /// makes it, that [`update_vertices`](Self::update_vertices) replaces
    /// often: it keeps the vertices' storage for the next update.
    #[must_use]
    pub fn dynamic_vertices<V: bytemuck::Pod>(&mut self, vertices: &[V]) -> VertexBuffer {
        self.context.add_dynamic_vertices(vertices)
    }

    /// Replaces the vertices of `buffer`, of the type `V`, with a copy of
    /// `vertices`, as many, which the next draw that reads them uploads.
    /// Returns false, leaving them be, for another number of vertices.
    pub fn update_vertices<V: bytemuck::Pod>(&mut self, buffer: &VertexBuffer, vertices: &[V]) -> bool {
        self.context.update_vertices(buffer, vertices)
    }

    /// A buffer of a copy of `indexes`, which the first draw that reads it
    /// uploads.
    #[must_use]
    pub fn indexes(&mut self, indexes: &[u16]) -> IndexBuffer {
        self.context.add_indexes(Indexes::new(indexes.to_vec()))
    }

    /// A dynamic index buffer sized for up to `capacity` indexes so
    /// [`update_indexes`](Self::update_indexes) can update it in place without
    /// reallocating GPU buffers or invalidating cached VAOs/render bundles.
    #[must_use]
    pub fn dynamic_indexes(&mut self, indexes: &[u16], capacity: usize) -> IndexBuffer {
        self.context.add_indexes(Indexes::dynamic(indexes, capacity))
    }

    /// Replaces the indexes of `buffer` in place when `indexes` fits in its
    /// capacity. Returns `false` if `buffer` is static or too small.
    pub fn update_indexes(&mut self, buffer: &IndexBuffer, indexes: &[u16]) -> bool {
        self.context.update_indexes(buffer, indexes)
    }

    /// The indexes of as many quads as 16-bit indexes reach, four vertices
    /// apart, two triangles each, which every mesh that draws such quads
    /// shares.
    #[must_use]
    pub fn quad_indexes(&mut self) -> IndexBuffer {
        self.context.quad_indexes()
    }

    /// A texture of `format`, sampled as `sampler` says, which
    /// [`write_texture`](Self::write_texture) makes and fills.
    #[must_use]
    pub fn texture(&mut self, format: TextureFormat, sampler: SamplerState) -> Texture {
        self.context.add_texture_with(|texture| {
            texture.set_format(format);
            texture.set_sampler(sampler);
        })
    }

    /// A texture of `image`, sampled as `sampler` says, which the first draw
    /// that binds it uploads.
    #[must_use]
    pub fn image_texture(&mut self, image: Rc<PremultipliedImage>, sampler: SamplerState) -> Texture {
        self.context.add_texture_with(|texture| {
            texture.set_image(Some(image));
            texture.set_sampler(sampler);
        })
    }

    /// A texture of `image` with a full chain of mips, sampled as `sampler`
    /// says, which the first draw that binds it uploads, making the mips
    /// from the image, as the upload of an image that
    /// [`set_image`](Self::set_image) sets does. A
    /// [`mipmapped`](SamplerState::mipmapped) sampler reads the mips.
    #[must_use]
    pub fn mipmapped_image_texture(&mut self, image: Rc<PremultipliedImage>, sampler: SamplerState) -> Texture {
        self.context.add_texture_with(|texture| {
            texture.set_image(Some(image));
            texture.set_mipmapped(true);
            texture.set_sampler(sampler);
        })
    }

    /// A texture of a raster image, which it shares, with a full chain of
    /// mips if `mipmapped`, sampled as `sampler` says, which the first draw
    /// that binds it uploads: a bitmap straight from the browser's decoder
    /// to the GPU (`RasterImage::Bitmap`).
    #[must_use]
    pub fn raster_texture(&mut self, image: RasterImage, sampler: SamplerState, mipmapped: bool) -> Texture {
        self.context.add_texture_with(|texture| {
            texture.set_image(Some(image));
            texture.set_mipmapped(mipmapped);
            texture.set_sampler(sampler);
        })
    }

    /// Makes `image` what `texture` holds, which the next draw that binds it
    /// uploads.
    pub fn set_image(&mut self, texture: &Texture, image: Rc<PremultipliedImage>) {
        if let Some(mut texture) = self.context.texture_mut(texture) {
            texture.set_image(Some(image));
        }
    }

    /// Writes `data`, the texels of an image of `size` in rows from the top,
    /// to the whole of `texture`, first making it of that size.
    pub fn write_texture(&mut self, texture: &Texture, data: &[u8], size: Size) -> Result<(), GpuError> {
        if self.context.texture(texture).is_some_and(|tex| tex.read_only) {
            return Err(GpuError::Invalid("read-only style image".into()));
        }
        self.context.upload_texture_data(self.gpu, texture, data, size)
    }

    /// Writes `data`, the texels of a sub-rectangle of `size` in rows from the
    /// top, at `(x, y)` of `texture`.
    pub fn write_texture_region(
        &mut self,
        texture: &Texture,
        data: &[u8],
        x: u32,
        y: u32,
        size: Size,
    ) -> Result<(), GpuError> {
        if self.context.texture(texture).is_some_and(|tex| tex.read_only) {
            return Err(GpuError::Invalid("read-only style image".into()));
        }
        self.context.upload_texture_region(self.gpu, texture, data, size, x, y)
    }

    /// Samples `texture` as `sampler` says, where a mesh doesn't say
    /// otherwise ([`Mesh::set_sampler`]).
    pub fn set_sampler(&mut self, texture: &Texture, sampler: SamplerState) {
        if let Some(mut texture) = self.context.texture_mut(texture) {
            texture.set_sampler(sampler);
        }
    }

    /// The size of `texture`, empty before it has one.
    #[must_use]
    pub fn texture_size(&self, texture: &Texture) -> Size {
        self.context.texture(texture).map_or_default(Texture2D::size)
    }

    /// The key of the variant of `program` that reads its properties of
    /// `uniforms` from their uniforms, for `projection`.
    #[must_use]
    pub fn shader_key(
        &self,
        program: &'static Program,
        uniforms: Uniforms,
        projection: ProjectionVariant,
    ) -> ShaderKey {
        self.context.shader_key(program, uniforms, projection)
    }

    /// What the backend's device allows.
    #[must_use]
    pub fn caps(&self) -> &Caps {
        self.context.caps()
    }

    /// Fails the frame being encoded with `message`, for a GPU operation of
    /// a layer that failed.
    pub fn fail(&mut self, message: String) {
        self.context.fail(message);
    }
}

/// A texture of the context's `Gpu`, which goes to the context's release
/// queue when it drops, as a [`Buffer`] does.
pub(crate) struct GpuTexture {
    id: TextureId,
    /// The bytes the rendering stats count it with, `None` where they don't.
    counted: Option<usize>,
    queue: Rc<ReleaseQueue>,
}

impl GpuTexture {
    #[must_use]
    pub(crate) fn id(&self) -> TextureId {
        self.id
    }
}

impl Drop for GpuTexture {
    fn drop(&mut self) {
        self.queue.push(match self.counted {
            Some(bytes) => Release::Texture(self.id, bytes),
            None => Release::Resource(self.id.into()),
        });
    }
}

/// A texture of the context's `Gpu` that draws share: a
/// [`Texture2D`](crate::draw::texture2d::Texture2D)'s, which bindings made
/// of it hold after the texture replaces it.
pub(crate) type SharedGpuTexture = Rc<GpuTexture>;

/// What the renderer makes its buffers and textures with: the rendering
/// stats that count them, the queue that they go to when they drop, the
/// epochs of its uniform buffer arrays, and what failed on the GPU in the
/// frame being encoded.
#[derive(Default)]
pub(crate) struct Device {
    pub(crate) stats: RenderingStats,
    pub(crate) queue: Rc<ReleaseQueue>,
    /// The last epoch a uniform buffer array took.
    uniform_epoch: u64,
    /// Incremented whenever a failed submission may have dropped pending
    /// uniform writes, so cached uniform bytes must be rewritten.
    write_failure_epoch: u64,
    /// Why the first GPU failure since [`take_failure`](Self::take_failure)
    /// failed.
    failure: Option<String>,
}

impl Device {
    /// Logs `message`, why something of the frame being encoded failed on
    /// the GPU, and keeps it as the frame's failure unless one came first.
    pub(crate) fn fail(&mut self, message: String) {
        tracing::error!(target: log_target::RENDER, error = message, "A GPU operation of the frame failed");
        self.failure.get_or_insert(message);
    }

    /// Whether something failed since the last [`take_failure`](Self::take_failure).
    pub(crate) fn failed(&self) -> bool {
        self.failure.is_some()
    }

    /// Why the first GPU failure since the last call failed, if one did.
    pub(crate) fn take_failure(&mut self) -> Option<String> {
        self.failure.take()
    }

    /// An epoch for a uniform buffer array that changed, one that no array
    /// of the device has had, and never 0.
    pub(crate) fn next_uniform_epoch(&mut self) -> u64 {
        self.uniform_epoch += 1;
        self.uniform_epoch
    }

    /// The current failure epoch for cached uniform buffer writes.
    #[must_use]
    pub(crate) fn write_failure_epoch(&self) -> u64 {
        self.write_failure_epoch
    }

    /// Invalidates cached uniform buffer writes after a failed submission.
    pub(crate) fn invalidate_uniform_writes(&mut self) {
        self.write_failure_epoch = self.write_failure_epoch.wrapping_add(1);
    }

    /// A buffer of `gpu` of `usage` holding `data`.
    pub(crate) fn buffer(&mut self, gpu: &mut dyn Gpu, usage: BufferUsage, data: &[u8]) -> Result<Buffer, GpuError> {
        self.buffer_of_size(gpu, usage, data, data.len())
    }

    /// A buffer of `gpu` of `usage` and `size` bytes, at least `data`'s,
    /// holding `data` at its start.
    pub(crate) fn buffer_of_size(
        &mut self,
        gpu: &mut dyn Gpu,
        usage: BufferUsage,
        data: &[u8],
        size: usize,
    ) -> Result<Buffer, GpuError> {
        let buffer = self.allocate(gpu, usage, size)?;
        write_bytes(gpu, &buffer, 0, data)?;
        buffer::count_write(&mut self.stats, usage, data.len(), false);
        Ok(buffer)
    }

    /// A buffer of `usage` holding the bytes of `data`, written from the JS
    /// array they're in.
    #[cfg(target_family = "wasm")]
    pub(crate) fn buffer_from_host(
        &mut self,
        gpu: &mut dyn Gpu,
        usage: BufferUsage,
        data: &mln_wire::host_bytes::HostBytes,
    ) -> Result<Buffer, GpuError> {
        let buffer = self.allocate(gpu, usage, data.len())?;
        if !data.is_empty()
            && let Some(array) = data.array()
        {
            gpu.write_buffer_from_host(buffer.id(), 0, &array)?;
        }
        Ok(buffer)
    }

    /// A buffer of `usage` that writes of up to `size` bytes fit in, which
    /// the stats count until the context destroys it.
    fn allocate(&mut self, gpu: &mut dyn Gpu, usage: BufferUsage, size: usize) -> Result<Buffer, GpuError> {
        let allocated = buffer::allocated_size(usage, size);
        let id = gpu.create_buffer(&BufferDesc { label: buffer::label(usage), usage, size: allocated as u64 })?;
        buffer::count(&mut self.stats, usage, allocated, 1);
        self.stats.total_buffers += 1;
        self.stats.total_buffer_objs += 1;
        Ok(Buffer::new(id, usage, size, &self.queue))
    }

    /// Writes `data` at the start of `buffer`, and counts the write. Fails
    /// if `data` is longer than the buffer.
    pub(crate) fn write(&mut self, gpu: &mut dyn Gpu, buffer: &Buffer, data: &[u8]) -> Result<(), GpuError> {
        self.write_at(gpu, buffer, 0, data)
    }

    /// Writes `data` at `offset` bytes into `buffer`, and counts the write.
    /// Fails for an `offset` that isn't a multiple of 4, and if `data`
    /// doesn't fit in the buffer from there.
    pub(crate) fn write_at(
        &mut self,
        gpu: &mut dyn Gpu,
        buffer: &Buffer,
        offset: usize,
        data: &[u8],
    ) -> Result<(), GpuError> {
        write_bytes(gpu, buffer, offset, data)?;
        buffer::count_write(&mut self.stats, buffer.usage(), data.len(), true);
        Ok(())
    }

    /// Writes `data` to the uniform or, with `storage`, storage buffer in
    /// `slot`, first making one if the slot has none or `data` doesn't fit
    /// in it: a storage buffer that replaces a smaller one at least doubles
    /// its size. Returns whether it made one in place of one the slot had,
    /// whose bindings its owner then drops.
    pub(crate) fn write_uniforms(
        &mut self,
        gpu: &mut dyn Gpu,
        slot: &mut Option<Buffer>,
        data: &[u8],
        storage: bool,
    ) -> bool {
        let usage = if storage { BufferUsage::Storage } else { BufferUsage::Uniform };
        if let Some(buffer) = slot.as_ref().filter(|buffer| buffer.usage() == usage && buffer.size() >= data.len()) {
            if let Err(error) = self.write(gpu, buffer, data) {
                self.fail(format!("Writing a buffer failed: {error}"));
            }
            return false;
        }
        let replaced = slot.is_some();
        let size = match slot.as_ref() {
            Some(old) if storage && old.usage() == usage => data.len().max(2 * old.size()),
            _ => data.len(),
        };
        *slot = match self.buffer_of_size(gpu, usage, data, size) {
            Ok(buffer) => Some(buffer),
            Err(error) => {
                self.fail(format!("Making a buffer failed: {error}"));
                None
            }
        };
        replaced
    }

    /// A texture of `gpu` of `desc`, which the stats count with `counted`
    /// bytes, or not at all with `None`, until the context destroys it.
    pub(crate) fn texture(
        &mut self,
        gpu: &mut dyn Gpu,
        desc: &TextureDesc<'_>,
        counted: Option<usize>,
    ) -> Result<GpuTexture, GpuError> {
        let id = gpu.create_texture(desc)?;
        if let Some(bytes) = counted {
            self.stats.num_created_textures += 1;
            self.stats.num_active_textures += 1;
            self.stats.mem_textures = self.stats.mem_textures.saturating_add(bytes);
        }
        Ok(GpuTexture { id, counted, queue: Rc::clone(&self.queue) })
    }

    /// A texture of `size` and `format` that passes draw into and nothing
    /// samples, such as a target's depth and stencil. The stats don't count
    /// it.
    pub(crate) fn attachment(
        &mut self,
        gpu: &mut dyn Gpu,
        label: &str,
        size: Size,
        format: TextureFormat,
    ) -> Result<GpuTexture, GpuError> {
        self.multisampled_attachment(gpu, label, size, format, 1, false)
    }

    /// A render-target-only texture of `size`, `format`, and `sample_count`.
    /// When `transient` is true, every pass over the texture must clear on
    /// load and discard on store, allowing backends to use on-chip tile memory.
    pub(crate) fn multisampled_attachment(
        &mut self,
        gpu: &mut dyn Gpu,
        label: &str,
        size: Size,
        format: TextureFormat,
        sample_count: u8,
        transient: bool,
    ) -> Result<GpuTexture, GpuError> {
        let usage = TextureUsage { render_target: true, transient, ..TextureUsage::default() };
        self.texture(gpu, &TextureDesc { label, size, format, usage, mipmapped: false, sample_count }, None)
    }
}

/// The bytes a texture of `size` and `format` that passes draw into takes,
/// as [`RenderingStats`] counts it: a depth and stencil format at 4 bytes a
/// texel, or 8 with a 32-bit depth and a stencil, though a backend may
/// store it in more.
pub(crate) fn attachment_bytes(size: Size, format: TextureFormat) -> u64 {
    let texel = match format {
        TextureFormat::Depth32Float | TextureFormat::Depth24PlusStencil8 => 4,
        TextureFormat::Depth32FloatStencil8 => 8,
        format => u64::from(format.bytes_per_texel().unwrap_or(4)),
    };
    u64::from(size.width) * u64::from(size.height) * texel
}

/// Writes `data` at `offset` bytes into `buffer` through `gpu`. Fails for
/// an `offset` that isn't a multiple of 4, and if `data` doesn't fit in the
/// buffer from there.
fn write_bytes(gpu: &mut dyn Gpu, buffer: &Buffer, offset: usize, data: &[u8]) -> Result<(), GpuError> {
    if !offset.is_multiple_of(4) || offset.checked_add(data.len()).is_none_or(|end| end > buffer.size()) {
        return Err(GpuError::Invalid(format!(
            "a write of {} bytes at {offset} to a buffer of {}",
            data.len(),
            buffer.size()
        )));
    }
    if data.is_empty() {
        return Ok(());
    }
    // `Gpu::write_buffer` takes whole 4-byte words, which the buffer's
    // size is rounded up to.
    let aligned = data.len() & !3;
    if aligned == data.len() {
        gpu.write_buffer(buffer.id(), offset as u64, data)
    } else {
        if aligned > 0 {
            gpu.write_buffer(buffer.id(), offset as u64, &data[..aligned])?;
        }
        let mut tail = [0u8; 4];
        let rem = &data[aligned..];
        tail[..rem.len()].copy_from_slice(rem);
        gpu.write_buffer(buffer.id(), (offset + aligned) as u64, &tail)
    }
}

/// What the tests of a crate of layer types run resources over: not API.
#[cfg(any(test, feature = "testing"))]
#[doc(hidden)]
impl Resources<'_> {
    /// Runs `f` with resources over a fake GPU, which it then tears down.
    pub fn with_test_resources<R>(f: impl FnOnce(&mut Resources<'_>) -> R) -> R {
        let mut gpu = crate::draw::fake_gpu::FakeGpu::default();
        let mut context = Context::new(*gpu.caps());
        let result = f(&mut Resources::new(&mut gpu, &mut context));
        context.tear_down(&mut gpu);
        result
    }

    /// Marks `target` as holding or not holding what was drawn into it, for tests.
    pub fn set_target_holds(&mut self, target: &Target, holds: bool) {
        if let Some(objects) = self.context.target_mut(target) {
            if holds {
                objects.declare();
            } else {
                objects.end(false);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw::fake_gpu::FakeGpu;

    /// Unaligned buffer writes split into the aligned prefix plus a zero-padded
    /// 4-byte tail word matching the GPU's 4-byte write requirement.
    #[test]
    fn unaligned_buffer_writes_zero_pad_trailing_word() {
        let mut gpu = FakeGpu::default();
        let mut context = Context::new(*gpu.caps());
        for data in [&[1u8][..], &[1, 2], &[1, 2, 3], &[1, 2, 3, 4, 5], &[1, 2, 3, 4, 5, 6], &[1, 2, 3, 4, 5, 6, 7]] {
            let buffer = context.device().buffer(&mut gpu, BufferUsage::Index, data).expect("upload");
            let mut expected = data.to_vec();
            expected.resize(data.len().next_multiple_of(4), 0);
            assert_eq!(gpu.buffer_bytes(buffer.id()), Some(expected.as_slice()));
        }
        context.tear_down(&mut gpu);
    }
}
