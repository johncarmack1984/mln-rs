//! An immutable view of a host or library allocated Metal texture.

use std::sync::atomic::{AtomicBool, Ordering};

use mln_gfx::{Error, Size};
use objc2::Message;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLDevice, MTLEvent, MTLGPUFamily, MTLPixelFormat, MTLResource, MTLSharedEvent, MTLStorageMode, MTLTexture,
    MTLTextureType, MTLTextureUsage,
};

use crate::Id;
use crate::gpu::texture_descriptor;

/// Premultiplied RGBA8, with row zero at the top. A producer may write
/// again once the last reference is gone, including GPU command buffers.
pub struct MetalImage {
    pub(crate) texture: Id<dyn MTLTexture>,
    pub(crate) ready: Option<(Id<dyn MTLEvent>, u64)>,
    release: Option<(Id<dyn MTLSharedEvent>, u64)>,
    release_armed: AtomicBool,
}

// SAFETY: Metal textures and shared events are thread-safe. All reads
// follow the producer's completion and only the producer writes.
unsafe impl Send for MetalImage {}
// SAFETY: all consumers only read the texture.
unsafe impl Sync for MetalImage {}

impl mln_gfx::gpu::GpuImageSource for MetalImage {}

impl MetalImage {
    /// Allocates a renderable texture on the map's device.
    pub fn allocate(device: &ProtocolObject<dyn MTLDevice>, size: Size) -> Result<Self, Error> {
        let modern = device.supportsFamily(MTLGPUFamily::Apple3) || device.supportsFamily(MTLGPUFamily::Mac2);
        let max_side = if modern { 16384 } else { 8192 };
        if size.is_empty() || size.width.max(size.height) > max_side {
            return Err(Error::invalid_argument("invalid Metal image dimensions"));
        }
        let descriptor = texture_descriptor(MTLPixelFormat::RGBA8Unorm, size);
        descriptor.setStorageMode(MTLStorageMode::Private);
        descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        let texture = device
            .newTextureWithDescriptor(&descriptor)
            .ok_or_else(|| Error::failed("Metal could not allocate an image"))?;
        Self::new(&texture)
    }

    /// Retains an existing texture. Complete writes before publishing or
    /// supply the event the producer will signal with [`Self::wait_for`].
    pub fn new(texture: &ProtocolObject<dyn MTLTexture>) -> Result<Self, Error> {
        if texture.pixelFormat() != MTLPixelFormat::RGBA8Unorm
            || texture.textureType() != MTLTextureType::Type2D
            || texture.sampleCount() != 1
            || texture.isFramebufferOnly()
            || texture.storageMode() == MTLStorageMode::Memoryless
        {
            return Err(Error::invalid_argument("expected a copyable 2D RGBA8Unorm Metal texture"));
        }
        Ok(Self { texture: texture.retain(), ready: None, release: None, release_armed: AtomicBool::new(false) })
    }

    /// The producer's render target.
    #[must_use]
    pub fn texture(&self) -> &ProtocolObject<dyn MTLTexture> {
        &self.texture
    }

    /// Wait on the GPU before copying the frame.
    pub fn wait_for(&mut self, event: &ProtocolObject<dyn MTLEvent>, value: u64) {
        self.ready = Some((event.retain(), value));
    }

    /// Signal a per-buffer event when no renderer can read this frame again.
    pub fn signal_release(&mut self, event: &ProtocolObject<dyn MTLSharedEvent>, value: u64) {
        self.release = Some((event.retain(), value));
        self.release_armed.store(true, Ordering::Release);
    }

    /// Cancels a previously configured [`Self::signal_release`] so dropping
    /// this image will not signal the event.
    pub fn cancel_release(&self) {
        self.release_armed.store(false, Ordering::Release);
    }
}

impl Drop for MetalImage {
    fn drop(&mut self) {
        if self.release_armed.load(Ordering::Acquire)
            && let Some((event, value)) = &self.release
        {
            event.setSignaledValue(*value);
        }
    }
}
