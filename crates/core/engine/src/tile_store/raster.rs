//! What a raster tile holds on the render thread: its decoded image. The
//! layers that draw it make their textures and quads of it.

use std::sync::Arc;

use mln_style::bitmap::PremultipliedImage;
use mln_style::size::Size;
#[cfg(target_family = "wasm")]
use mln_wire::host_bitmap::HostBitmap;
use mln_wire::{Reader, Wire, Writer};

use crate::draw::identity::SimpleIdentity;
use crate::layer::layer_drawing::MadeFrom;

/// A decoded raster image, as a texture uploads it. Its clones share it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RasterImage {
    /// Premultiplied RGBA8 texels in memory.
    Pixels(Arc<PremultipliedImage>),
    /// In the browser, the `ImageBitmap` of a raster tile, with premultiplied
    /// texels, that the browser decoded: its texels never enter wasm memory,
    /// and a texture uploads them straight to the GPU.
    #[cfg(target_family = "wasm")]
    Bitmap(HostBitmap),
}

impl RasterImage {
    /// The image's size, in texels.
    #[must_use]
    pub fn size(&self) -> Size {
        match self {
            RasterImage::Pixels(image) => image.size,
            #[cfg(target_family = "wasm")]
            RasterImage::Bitmap(bitmap) => Size::new(bitmap.width(), bitmap.height()),
        }
    }

    /// The image's texels, where they are in memory: not a bitmap's.
    #[must_use]
    #[cfg_attr(not(target_family = "wasm"), expect(clippy::unnecessary_wraps, reason = "only wasm has bitmaps"))]
    pub fn pixels(&self) -> Option<&PremultipliedImage> {
        match self {
            RasterImage::Pixels(image) => Some(image),
            #[cfg(target_family = "wasm")]
            RasterImage::Bitmap(_) => None,
        }
    }
}

impl From<PremultipliedImage> for RasterImage {
    fn from(image: PremultipliedImage) -> Self {
        RasterImage::Pixels(Arc::new(image))
    }
}

/// A bitmap travels only as a payload (`mln_wire::payload::bitmap`).
impl Wire for RasterImage {
    fn write(&self, w: &mut Writer<'_>) {
        match self {
            RasterImage::Pixels(image) => {
                w.push(0);
                image.write(w);
            }
            #[cfg(target_family = "wasm")]
            RasterImage::Bitmap(bitmap) => {
                w.push(1);
                mln_wire::payload::bitmap::write(bitmap, w);
            }
        }
    }

    fn read(r: &mut Reader<'_>) -> Option<Self> {
        match r.byte()? {
            0 => PremultipliedImage::read(r).map(RasterImage::from),
            #[cfg(target_family = "wasm")]
            1 => mln_wire::payload::bitmap::read(r).map(RasterImage::Bitmap),
            _ => r.fail_tag(),
        }
    }
}

/// A raster tile's image.
pub struct RasterContents {
    id: SimpleIdentity,
    pub(crate) image: RasterImage,
}

impl RasterContents {
    /// Contents of `image`, which they share.
    #[must_use]
    pub(crate) fn new(image: RasterImage) -> Self {
        RasterContents { id: SimpleIdentity::new(), image }
    }

    /// The contents' identity, by which the layers keep what they make of
    /// them.
    #[must_use]
    pub(crate) fn id(&self) -> SimpleIdentity {
        self.id
    }

    /// What a layer's value of a tile of these contents is made from: their
    /// identity and the active tile mask's stamp.
    #[must_use]
    pub(crate) fn stamp(&self, mask: &crate::tile_store::tile_mask::TileMask) -> MadeFrom {
        (self.id, [mask.stamp(), 0])
    }
}
