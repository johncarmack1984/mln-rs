//! An immutable view of a host or library allocated Metal texture or
//! IOSurface.

use std::sync::atomic::{AtomicBool, Ordering};

use mln_gfx::{Error, Size};
use objc2::Message;
use objc2::runtime::ProtocolObject;
use objc2_core_foundation::{CFDictionary, CFNumber, CFRetained, CFString};
use objc2_io_surface::{
    IOSurfaceRef, kIOSurfaceBytesPerElement, kIOSurfaceBytesPerRow, kIOSurfaceHeight, kIOSurfacePixelFormat,
    kIOSurfaceWidth,
};
use objc2_metal::{
    MTLDevice, MTLEvent, MTLGPUFamily, MTLPixelFormat, MTLResource, MTLSharedEvent, MTLStorageMode, MTLTexture,
    MTLTextureType, MTLTextureUsage,
};

use crate::Id;
use crate::gpu::texture_descriptor;

/// `kCVPixelFormatType_32RGBA` ('RGBA'), matching `MTLPixelFormatRGBA8Unorm`.
const PIXEL_FORMAT_RGBA: u32 = 0x5247_4241;
const BYTES_PER_ELEMENT: i64 = 4;

fn validate_dimensions(device: &ProtocolObject<dyn MTLDevice>, size: Size) -> Result<(), Error> {
    let modern = device.supportsFamily(MTLGPUFamily::Apple3) || device.supportsFamily(MTLGPUFamily::Mac2);
    let max_side = if modern { 16384 } else { 8192 };
    if size.is_empty() || size.width.max(size.height) > max_side {
        return Err(Error::invalid_argument("invalid Metal image dimensions"));
    }
    Ok(())
}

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
        validate_dimensions(device, size)?;
        let descriptor = texture_descriptor(MTLPixelFormat::RGBA8Unorm, size);
        descriptor.setStorageMode(MTLStorageMode::Private);
        descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        let texture = device
            .newTextureWithDescriptor(&descriptor)
            .ok_or_else(|| Error::failed("Metal could not allocate an image"))?;
        Self::new(&texture)
    }

    /// Allocates an RGBA8 `IOSurface` and a Metal texture over it on `device`,
    /// for cross-API hosts that render into the surface and publish it back.
    pub fn allocate_iosurface(
        device: &ProtocolObject<dyn MTLDevice>,
        size: Size,
    ) -> Result<(Self, CFRetained<IOSurfaceRef>), Error> {
        validate_dimensions(device, size)?;
        // SAFETY: the keys are IOSurface's own.
        let keys: [&CFString; 5] = unsafe {
            [kIOSurfaceWidth, kIOSurfaceHeight, kIOSurfaceBytesPerElement, kIOSurfaceBytesPerRow, kIOSurfacePixelFormat]
        };
        // SAFETY: as above.
        let bytes_per_row = IOSurfaceRef::align_property(
            unsafe { kIOSurfaceBytesPerRow },
            size.width as usize * BYTES_PER_ELEMENT as usize,
        );
        let values = [
            CFNumber::new_i64(i64::from(size.width)),
            CFNumber::new_i64(i64::from(size.height)),
            CFNumber::new_i64(BYTES_PER_ELEMENT),
            CFNumber::new_i64(bytes_per_row as i64),
            CFNumber::new_i64(i64::from(PIXEL_FORMAT_RGBA)),
        ];
        let values: Vec<&CFNumber> = values.iter().map(|value| &**value).collect();
        let properties = CFDictionary::<CFString, CFNumber>::from_slices(&keys, &values);
        // SAFETY: the properties map IOSurface's keys to numbers.
        let surface = unsafe { IOSurfaceRef::new(properties.as_opaque()) }
            .ok_or_else(|| Error::failed("IOSurface can't make an RGBA8 surface"))?;
        let descriptor = texture_descriptor(MTLPixelFormat::RGBA8Unorm, size);
        descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        let texture = device
            .newTextureWithDescriptor_iosurface_plane(&descriptor, &surface, 0)
            .ok_or_else(|| Error::failed("Metal can't make a texture of the RGBA8 IOSurface"))?;
        let image = Self::new(&texture)?;
        Ok((image, surface))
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

/// An RGBA8 `IOSurface` published without requiring a Metal device up front;
/// the renderer wraps it on its own `MTLDevice` when copying.
pub struct IoSurfaceImage {
    pub(crate) surface: CFRetained<IOSurfaceRef>,
    pub(crate) size: Size,
    pub(crate) ready: Option<(Id<dyn MTLEvent>, u64)>,
}

// SAFETY: IOSurfaceRef and Metal events are thread-safe for read-only imports
// and release from any thread.
unsafe impl Send for IoSurfaceImage {}
// SAFETY: all consumers only read the surface.
unsafe impl Sync for IoSurfaceImage {}

impl mln_gfx::gpu::GpuImageSource for IoSurfaceImage {}

impl IoSurfaceImage {
    /// Retains an existing premultiplied RGBA8 `IOSurface` (`'RGBA'` /
    /// `kCVPixelFormatType_32RGBA`).
    pub fn new(surface: &IOSurfaceRef) -> Result<Self, Error> {
        let width =
            u32::try_from(surface.width()).map_err(|_| Error::invalid_argument("IOSurface width overflows u32"))?;
        let height =
            u32::try_from(surface.height()).map_err(|_| Error::invalid_argument("IOSurface height overflows u32"))?;
        let size = Size::new(width, height);
        if size.is_empty() {
            return Err(Error::invalid_argument("IOSurface dimensions must be non-zero"));
        }
        if surface.pixel_format() != PIXEL_FORMAT_RGBA {
            return Err(Error::invalid_argument("expected an RGBA8 ('RGBA') IOSurface"));
        }
        Ok(Self { surface: surface.retain().into(), size, ready: None })
    }

    /// Dimensions in pixels.
    #[must_use]
    pub fn size(&self) -> Size {
        self.size
    }

    /// Wait on the GPU before copying the frame.
    pub fn wait_for(&mut self, event: &ProtocolObject<dyn MTLEvent>, value: u64) {
        self.ready = Some((event.retain(), value));
    }
}
