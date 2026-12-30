//! Images: the codecs (`decode_image` for PNG, JPEG and WebP, and
//! `encode_png`), which fail with an error that carries a message.
//!
//! `decoder::decode` is how the map's code decodes images: with
//! `decode_image` natively, and with the browser's decoders on wasm.
//!
//! The style's images, as the renderer's layouts request them, are in
//! `image_store`, and the sprite parser in [`sprite`].

#[cfg(target_family = "wasm")]
mod browser_decoder;
pub(crate) mod decoder;
mod frame;
mod glyph;
#[expect(clippy::module_inception, reason = "`image::image` holds `decode_image`")]
mod image;
pub(crate) mod provider;
pub use frame::{DynamicImageTarget, GpuImage, GpuImageSource, ImageFrame, ImageFrames, WeakGpuImage};
pub(crate) mod image_store;
#[cfg(not(target_family = "wasm"))]
mod jpeg_reader;
#[cfg(any(not(target_family = "wasm"), feature = "font-face-shaper"))]
mod png_reader;
#[cfg(not(target_family = "wasm"))]
pub(crate) mod png_writer;
pub(crate) mod premultiply;
pub mod sprite;
#[cfg(not(target_family = "wasm"))]
mod webp_reader;

#[cfg(not(target_family = "wasm"))]
pub use image::decode_image;
pub use image_store::{ImageStore, ImageType};
#[cfg(any(not(target_family = "wasm"), feature = "font-face-shaper"))]
pub use png_reader::decode_png;
#[cfg(not(target_family = "wasm"))]
pub use png_writer::encode_png;
