//! The browser's decoders as the `ImageDecoder`, so that the Rust PNG and
//! WebP decoders stay out of the wasm module.
//!
//! `createImageBitmap` decodes without premultiplying or converting colours,
//! as the native decoders decode, and its straight RGBA8 texels are read back
//! through a `VideoFrame` or an `OffscreenCanvas` (`web_glue.js`), then
//! premultiplied as the Rust decoders premultiply them.
//!
//! A raster tile's image skips the readback (`decode_bitmap`): the browser
//! premultiplies its texels as it decodes them, and the bitmap goes to the
//! GPU as it is.

use js_sys::{Array, Uint8Array};
use mln_style::bitmap::UnassociatedImage;
use mln_style::error::Error;
use mln_style::size::Size;
use mln_wire::host_bitmap::HostBitmap;
use wasm_bindgen::prelude::*;

use crate::image::decoder::{DecodeDone, ImageDecoder, Source};
use crate::image::image::ImageType;
use crate::image::premultiply::premultiply;
use crate::tile_store::raster::RasterImage;
use crate::web::{decode_bitmap_js, decode_straight_js, settle_promise};

pub(crate) struct BrowserDecoder;

impl BrowserDecoder {
    pub(crate) fn decode_straight(
        data: Source<'_>,
        kind: ImageType,
        done: Box<dyn FnOnce(Result<UnassociatedImage, Error>)>,
    ) {
        let bytes = match source_bytes(data) {
            Ok(bytes) => bytes,
            Err(error) => return done(Err(decode_error(kind, &error))),
        };
        let promise = decode_straight_js(&bytes);
        settle_promise(&promise, move |outcome| {
            let image = outcome.and_then(|val| {
                let arr: Array = val.dyn_into()?;
                let width = arr.get(0).as_f64().unwrap_or(0.0) as u32;
                let height = arr.get(1).as_f64().unwrap_or(0.0) as u32;
                let pixels: Uint8Array = arr.get(2).dyn_into()?;
                Ok(UnassociatedImage::from_vec(Size::new(width, height), pixels.to_vec()))
            });
            done(image.map_err(|error| decode_error(kind, &error)));
        });
    }

    /// Decodes a raster tile's image into a bitmap of premultiplied texels,
    /// which a texture uploads as it is.
    pub(crate) fn decode_bitmap(data: Source<'_>, kind: ImageType, done: Box<dyn FnOnce(Result<RasterImage, Error>)>) {
        let bytes = match source_bytes(data) {
            Ok(bytes) => bytes,
            Err(error) => return done(Err(decode_error(kind, &error))),
        };
        let promise = decode_bitmap_js(&bytes, true);
        settle_promise(&promise, move |outcome| {
            let bitmap = outcome.and_then(JsCast::dyn_into::<web_sys::ImageBitmap>);
            done(
                bitmap
                    .map(|bitmap| RasterImage::Bitmap(HostBitmap::new(bitmap)))
                    .map_err(|error| decode_error(kind, &error)),
            );
        });
    }
}

impl ImageDecoder for BrowserDecoder {
    fn decode(&self, data: Source<'_>, kind: ImageType, done: DecodeDone) {
        Self::decode_straight(data, kind, Box::new(move |result| done(result.map(premultiply))));
    }
}

fn source_bytes(data: Source<'_>) -> Result<Uint8Array, JsValue> {
    match data {
        Source::Memory(bytes) => Ok(Uint8Array::from(bytes)),
        Source::Host(bytes) => bytes.array().ok_or_else(|| JsValue::from_str("host bytes of another thread")),
    }
}

fn decode_error(kind: ImageType, error: &JsValue) -> Error {
    let error = error.as_string().unwrap_or_else(|| format!("{error:?}"));
    let format = match kind {
        ImageType::Png => "PNG",
        ImageType::Webp => "WebP",
        ImageType::Jpeg => "JPEG",
    };
    Error::invalid_argument(format!("invalid {format}: {error}"))
}
