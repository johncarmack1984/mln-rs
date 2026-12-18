//! Frames of a dynamic style image. A map and its renderers share the
//! latest frame until the next publication or a change of registration.

use std::sync::Arc;

use mln_gfx::gpu::TextureRegion;
pub use mln_gfx::gpu::{GpuImage, GpuImageSource, WeakGpuImage};
use mln_style::bitmap::PremultipliedImage;
use mln_style::hash::HashMap;
use mln_style::size::Size;

/// One immutable frame, in premultiplied RGBA8 with the top row first.
#[derive(Clone, Debug)]
pub enum ImageFrame {
    Pixels(PremultipliedImage),
    /// A region of a native texture on the rendering device, wrapped in a
    /// [`GpuImage`] from the backend's `MetalImage`, `VulkanImage`, `GlImage`,
    /// `D3d12Image` or `WebGpuImage`. Its synchronization and ownership rules
    /// apply until the last use, including while the image is paused.
    ///
    /// Several frames can share one allocation with different regions.
    /// Publication validates the size. The renderer checks compatibility
    /// with its device and the bounds of each copy when drawing; after a
    /// device change, a frame from the old device draws nothing until the host
    /// publishes again on the new device.
    Texture {
        source: GpuImage,
        region: TextureRegion,
    },
}

impl ImageFrame {
    /// A frame backed by CPU premultiplied RGBA8 pixels.
    #[must_use]
    pub fn pixels(image: PremultipliedImage) -> Self {
        Self::Pixels(image)
    }

    /// A frame backed by `region` of `source` on the rendering device.
    #[must_use]
    pub fn texture(source: impl Into<GpuImage>, region: TextureRegion) -> Self {
        Self::Texture { source: source.into(), region }
    }

    /// Whether this frame references a GPU texture on a specific device.
    #[must_use]
    pub fn is_gpu(&self) -> bool {
        matches!(self, Self::Texture { .. })
    }

    pub(crate) fn size(&self) -> Size {
        match self {
            Self::Pixels(image) => image.size,
            Self::Texture { region, .. } => Size::new(region.size.width, region.size.height),
        }
    }
}

impl From<PremultipliedImage> for ImageFrame {
    fn from(image: PremultipliedImage) -> Self {
        Self::Pixels(image)
    }
}

/// What a published dynamic frame updates: a registered dynamic style image or
/// an empty image source.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum DynamicImageTarget {
    /// A dynamic style image registered in the style.
    StyleImage(String),
    /// An empty image source (one with no `url` or static image) in the style.
    ImageSource(String),
}

/// One snapshot shared by every consumer in a render update.
pub type ImageFrames = HashMap<String, Arc<ImageFrame>>;
