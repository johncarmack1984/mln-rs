// The `image-webp` crate decodes. Lossy (VP8) images use its bilinear
// ("fancy") chroma upsampling.

use std::io::Cursor;

use mln_style::bitmap::{PremultipliedImage, UnassociatedImage};
use mln_style::error::Error;
use mln_style::size::Size;

use crate::image::image::{expand_to_rgba, rgba_buffer};
use crate::image::premultiply::premultiply;

pub(crate) fn decode_webp(data: &[u8]) -> Result<PremultipliedImage, Error> {
    decode_webp_straight(data).map(premultiply)
}

pub(crate) fn decode_webp_straight(data: &[u8]) -> Result<UnassociatedImage, Error> {
    let invalid = |e: image_webp::DecodingError| Error::invalid_argument(format!("invalid WebP: {e}"));
    let mut decoder = image_webp::WebPDecoder::new(Cursor::new(data)).map_err(invalid)?;

    let (width, height) = decoder.dimensions();
    let size = Size::new(width, height);
    // RGBA, with opaque alpha for images without alpha: an RGB image decodes
    // to the front of the RGBA one, which then widens its pixels in place.
    let mut rgba = rgba_buffer(size, "WebP")?;
    let buffer_size =
        decoder.output_buffer_size().ok_or_else(|| Error::invalid_argument("invalid WebP: image too large"))?;
    decoder.read_image(&mut rgba[..buffer_size]).map_err(invalid)?;
    if !decoder.has_alpha() {
        expand_to_rgba(&mut rgba, |[r, g, b]| [r, g, b, 255]);
    }

    Ok(UnassociatedImage::from_vec(size, rgba))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_opaque_webp_canvas_must_fit_as_rgba_before_reading_pixels() {
        let mut data = Vec::new();
        let mut encoder = image_webp::WebPEncoder::new(&mut data);
        // Metadata selects the extended container with a separate canvas size.
        encoder.set_exif_metadata(vec![0]);
        encoder.encode(&[0, 0, 0], 1, 1, image_webp::ColorType::Rgb8).unwrap();
        // The VP8X canvas stores width and height minus one as 24-bit integers.
        data[24..27].copy_from_slice(&4096u32.to_le_bytes()[..3]);
        data[27..30].copy_from_slice(&4095u32.to_le_bytes()[..3]);
        assert_eq!(decode_webp(&data).unwrap_err(), Error::invalid_argument("invalid WebP: image too large"));
    }
}
