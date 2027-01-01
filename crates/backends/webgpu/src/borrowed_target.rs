//! A ring of the host's textures, on the device that renders into them, that
//! frames are drawn into and given back to the host. Both sides submit to the
//! device's one queue, which orders the host's reads after the frame and the
//! next frame after the host's reads.

use std::convert::Infallible;

use mln_gfx::gpu::{GpuError, TargetFormats, TextureFormat, TextureId, TextureUsage};
use mln_gfx::ring::{self, RingBackend, RingTextures};
use mln_gfx::{ConsumerSync, DepthStencilFormat, DepthStencilFormats, Error, Size, SyncKind, SyncKinds, SyncPlan};
use wasm_bindgen::JsValue;

use crate::{Device, RendererBackend, WebGpu, js};

/// A host `GPUTexture` that can be imported as a render attachment.
#[derive(Clone, Debug, PartialEq)]
pub struct Texture {
    value: JsValue,
    size: Size,
    format: TextureFormat,
    usage: u32,
}

impl Texture {
    /// Checks the attachment shape and rejects transient textures, which cannot store the frame.
    pub fn new(value: JsValue) -> Result<Self, Error> {
        let mut info = [0; 4];
        if !js::texture_info(&value, &mut info) {
            return Err(Error::invalid_argument("expected a single-sample 2D GPUTexture render attachment"));
        }
        if info[3] & js::texture_usage::TRANSIENT_ATTACHMENT != 0 {
            return Err(Error::invalid_argument("a host texture must store the frame's contents"));
        }
        let format = crate::gpu::texture_format_from_code(info[2])
            .ok_or_else(|| Error::unsupported("unknown WebGPU texture format"))?;
        Ok(Self { value, size: Size::new(info[0], info[1]), format, usage: info[3] })
    }

    #[must_use]
    pub fn format(&self) -> TextureFormat {
        self.format
    }
}

/// A ring of the host's 2D textures, of `size` pixels and one format, with
/// one layer, one mip level, one sample and `RENDER_ATTACHMENT` usage.
#[derive(Clone, Debug, PartialEq)]
pub struct BorrowedTextures {
    pub textures: Vec<Texture>,
    pub size: Size,
    /// The host's textures that frames draw their depth and stencil into
    /// and store, one for each of `textures`, of their size and kind and one
    /// depth and stencil format, or none for depth of the target's own.
    pub depth_textures: Vec<Texture>,
}

impl BorrowedTextures {
    /// The kinds of sync with which the host can wait for a frame and the
    /// target for the host's reads: both share the device's queue.
    #[must_use]
    pub fn sync_kinds() -> SyncPlan {
        let consumer = SyncKinds::of(&[SyncKind::CpuComplete, SyncKind::QueueOrder]);
        let producer = SyncKinds::of(&[SyncKind::QueueOrder]);
        SyncPlan { producer, consumer }
    }

    /// The formats of the depth textures that frames draw into on `device`.
    #[must_use]
    pub fn depth_stencil_formats(device: &Device) -> DepthStencilFormats {
        let formats = DepthStencilFormats::of(&[DepthStencilFormat::Depth24Stencil8]);
        if device.limits().has_depth32float_stencil8 {
            formats.with(DepthStencilFormat::Depth32FloatStencil8)
        } else {
            formats
        }
    }

    /// Checks the textures against their ring.
    ///
    /// Fails with [`ErrorKind::InvalidArgument`](mln_gfx::ErrorKind) for a
    /// texture of another size than the ring's, of another format than the
    /// first, or that a frame can't render into, for depth textures that
    /// aren't one for each texture, and with
    /// [`ErrorKind::Unsupported`](mln_gfx::ErrorKind) for depth textures of
    /// no depth and stencil format.
    pub fn check(&self) -> Result<(), Error> {
        if self.textures.is_empty() {
            return Err(Error::invalid_argument("a ring needs at least one texture"));
        }
        if let Some(depth) = self.depth_textures.first() {
            if self.depth_textures.len() != self.textures.len() {
                return Err(Error::invalid_argument("a ring's depth textures must be one for each of its textures"));
            }
            if depth_stencil_format(depth.format()).is_none() {
                return Err(Error::unsupported("a ring's depth textures must have a depth and stencil format"));
            }
        }
        for (list, depth) in [(&self.textures, false), (&self.depth_textures, true)] {
            for texture in list {
                if texture.size != self.size
                    || texture.format.is_depth() != depth
                    || Some(texture.format) != list.first().map(Texture::format)
                {
                    return Err(Error::invalid_argument("each attachment must match the ring's size and format"));
                }
            }
        }
        Ok(())
    }

    fn format(&self) -> Option<TextureFormat> {
        self.textures.first().map(Texture::format)
    }

    fn depth_format(&self) -> Option<TextureFormat> {
        self.depth_textures.first().map(Texture::format)
    }
}

impl RingTextures for BorrowedTextures {
    type Image = Texture;

    fn images(&self) -> &[Texture] {
        &self.textures
    }

    fn same_image(a: &Texture, b: &Texture) -> bool {
        a == b
    }

    fn size(&self) -> Size {
        self.size
    }

    fn has_depth(&self) -> bool {
        !self.depth_textures.is_empty()
    }
}

/// The depth and stencil format that `format` is, if it is one.
#[must_use]
pub fn depth_stencil_format(format: TextureFormat) -> Option<DepthStencilFormat> {
    match format {
        TextureFormat::Depth24PlusStencil8 => Some(DepthStencilFormat::Depth24Stencil8),
        TextureFormat::Depth32FloatStencil8 => Some(DepthStencilFormat::Depth32FloatStencil8),
        _ => None,
    }
}

/// Frames drawn into the host's textures, each given back to the host.
pub type BorrowedTarget = ring::BorrowedTarget<WebGpuRing>;

/// A [`BorrowedTarget`]'s part on WebGPU: both sides share the device's
/// queue, so frames need no separate sync objects.
pub struct WebGpuRing;

impl RingBackend for WebGpuRing {
    type Gpu = WebGpu;
    type Renderer = RendererBackend;
    type Textures = BorrowedTextures;
    type Wait = Infallible;
    type Handed = Infallible;

    /// Fails as [`BorrowedTextures::check`] does, and with
    /// [`ErrorKind::Unsupported`](mln_gfx::ErrorKind) for a producer kind
    /// the target can't hand over.
    fn new(_backend: &mut RendererBackend, textures: &BorrowedTextures, producer: SyncKind) -> Result<Self, Error> {
        textures.check()?;
        if !BorrowedTextures::sync_kinds().producer.contains(producer) {
            return Err(Error::unsupported(format!("a WebGPU target hands frames over with no {producer:?}")));
        }
        Ok(WebGpuRing)
    }

    /// Fails with [`ErrorKind::Unsupported`](mln_gfx::ErrorKind) for another
    /// format or depth format, or depth textures where the ring had none, and
    /// as [`BorrowedTextures::check`] does.
    fn check_replacement(&self, current: &BorrowedTextures, next: &BorrowedTextures) -> Result<(), Error> {
        if (next.format(), next.depth_format()) != (current.format(), current.depth_format()) {
            return Err(Error::unsupported("a ring keeps its formats, and its depth textures or their lack"));
        }
        next.check()
    }

    /// Fails with [`ErrorKind::Unsupported`](mln_gfx::ErrorKind) for a color
    /// format that `WebGpu` has no texture of.
    fn targets(gpu: &WebGpu, textures: &BorrowedTextures) -> Result<TargetFormats, Error> {
        let depth_stencil = textures.depth_format().unwrap_or_else(|| {
            if gpu.device().limits().has_depth32float_stencil8 {
                TextureFormat::Depth32FloatStencil8
            } else {
                TextureFormat::Depth24PlusStencil8
            }
        });
        Ok(TargetFormats::single(textures.format(), Some(depth_stencil)))
    }

    fn import(gpu: &mut WebGpu, textures: &BorrowedTextures, slot: usize, depth: bool) -> Result<TextureId, GpuError> {
        let list = if depth { &textures.depth_textures } else { &textures.textures };
        let texture = list.get(slot).ok_or_else(|| GpuError::invalid(format!("the ring has no slot {slot}")))?;
        let usage = TextureUsage {
            sampled: false,
            render_target: true,
            copy_src: texture.usage & js::texture_usage::COPY_SRC != 0,
            transient: false,
        };
        Ok(gpu.import_texture_handle(js::store(&texture.value), texture.size, Some(texture.format), usage))
    }

    fn wait_for(&mut self, _gpu: &mut WebGpu, consumer: ConsumerSync) -> Result<Option<Infallible>, Error> {
        match consumer.sync.kind {
            SyncKind::CpuComplete | SyncKind::QueueOrder => Ok(None),
            kind => Err(Error::unsupported(format!("the WebGPU target waits for no {kind:?}"))),
        }
    }
}
