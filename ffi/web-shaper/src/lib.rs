//! The browser build's font-face shaper: `mln_engine`'s `Shaper` in a wasm
//! module of its own. The map's Web Worker (examples/web) imports it the
//! first time a style declares font faces, a second instance beside its own,
//! and calls it through JavaScript as its map's `FontFaceEngine`
//! (examples/web/src/shaper.rs). Maps without font faces never download
//! it.

#![cfg(target_arch = "wasm32")]
#![warn(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg_attr(not(test), warn(clippy::unreachable, clippy::print_stdout, clippy::print_stderr))]

use std::num::NonZeroU16;

use mln_engine::text::font_face_wire::{WireGlyph, WireMetrics};
use mln_engine::text::glyph::{FontData, Glyph, GlyphFont, GlyphID};
use mln_engine::text::tiny_sdf::{SdfScratch, to_sdf_with};
use mln_engine::text::{ShapeDirection, ShapedText, Shaper};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console)]
    fn error(message: &str);
}

/// A panic traps the instance, and the caller's binding turns the trap into
/// an error; the message goes to the console first.
#[wasm_bindgen(start)]
fn start() {
    std::panic::set_hook(Box::new(|info| error(&info.to_string())));
}

/// Opens a font with the map's encoded `FontFaceLoadOptions`. The face keeps
/// `data` instead of copying it.
#[wasm_bindgen(js_name = openFace)]
#[must_use]
pub fn open_face(font: u16, data: Vec<u8>, face_index: u32, options: &[u8]) -> Option<Face> {
    let data = FontData::from(data).with_face_index(face_index);
    let font = GlyphFont::face(NonZeroU16::new(font)?);
    let options = mln_wire::from_slice(options).ok()?;
    let shaper = Shaper::with_options(font, data, &options);
    shaper.valid().then_some(Face { shaper, font })
}

/// A font file `openFace` opened.
#[wasm_bindgen]
pub struct Face {
    shaper: Shaper,
    font: GlyphFont,
}

#[wasm_bindgen]
impl Face {
    /// Shapes `text` in the direction `ShapeDirection::code` numbered
    /// `direction`, in `language`, a BCP 47 tag, or empty for the font's
    /// default forms: a [`WireGlyph`] record per glyph. An unknown direction
    /// shapes nothing.
    pub fn shape(&self, text: &str, direction: u8, language: &str) -> Vec<f32> {
        let text: Vec<char> = text.chars().collect();
        let mut shaped = ShapedText::default();
        if let Some(direction) = ShapeDirection::from_code(direction) {
            self.shaper.shape(&text, direction, Some(language).filter(|tag| !tag.is_empty()), &mut shaped);
        }
        shaped
            .glyphs
            .iter()
            .flat_map(|glyph| {
                WireGlyph { code: glyph.id.code, cluster: glyph.cluster, flags: glyph.flags, adjust: glyph.adjust }
                    .encode()
            })
            .collect()
    }

    /// The glyph the font maps `c` to, unshaped; `undefined` unless the
    /// face draws one.
    #[wasm_bindgen(js_name = glyphOf)]
    #[must_use]
    pub fn glyph_of(&self, c: char) -> Option<u16> {
        self.shaper.glyph_of(c).map(|glyph| glyph.code)
    }

    /// Returns whether `code` is a color glyph (`COLR`, `sbix`, or `CBDT`).
    #[wasm_bindgen(js_name = isColorGlyph)]
    #[must_use]
    pub fn is_color_glyph(&self, code: u16) -> bool {
        self.shaper.is_color_glyph(GlyphID::with_type(code, self.font))
    }

    /// Classifies newly encountered glyphs in one call from the map worker.
    #[wasm_bindgen(js_name = colorGlyphs)]
    #[must_use]
    pub fn color_glyphs(&self, codes: &[u16]) -> Vec<u16> {
        codes.iter().copied().filter(|&code| self.is_color_glyph(code)).collect()
    }

    /// Rasterizes the glyph `code` as `[metrics, bitmap]`, the metrics a
    /// `Float64Array` of one [`WireMetrics`] record, the bitmap a
    /// `Uint8Array`.
    pub fn rasterize(&self, code: u16) -> js_sys::Array {
        let glyph = self.shaper.rasterize_glyph(GlyphID::with_type(code, self.font));
        let metrics = WireMetrics { metrics: glyph.metrics, bitmap: glyph.bitmap.size() }.encode();
        let metrics = js_sys::Float64Array::from(&metrics[..]);
        let bitmap = js_sys::Uint8Array::from(glyph.bitmap.data());
        js_sys::Array::of2(&metrics, &bitmap)
    }

    /// Shapes a batch of concatenated UTF-8 runs in `language`, as `shape`
    /// does, in one Wasm call, each in the direction `ShapeDirection::code`
    /// numbers, returning `[counts: Uint32Array, glyphs: Float32Array]` with
    /// a [`WireGlyph`] record per glyph. A run in an unknown direction shapes
    /// nothing.
    #[wasm_bindgen(js_name = shapeBatch)]
    pub fn shape_batch(&self, texts: &str, byte_lengths: &[u32], directions: &[u8], language: &str) -> js_sys::Array {
        let language = Some(language).filter(|tag| !tag.is_empty());
        let mut counts = Vec::with_capacity(byte_lengths.len());
        let mut glyphs = Vec::new();
        let mut chars = Vec::new();
        let mut shaped = ShapedText::default();
        let mut offset = 0usize;
        for (&len, &direction) in byte_lengths.iter().zip(directions) {
            let end = offset.saturating_add(len as usize);
            chars.clear();
            shaped.glyphs.clear();
            if let (Some(slice), Some(direction)) = (texts.get(offset..end), ShapeDirection::from_code(direction)) {
                chars.extend(slice.chars());
                self.shaper.shape(&chars, direction, language, &mut shaped);
            }
            offset = end;
            counts.push(shaped.glyphs.len() as u32);
            glyphs.reserve(shaped.glyphs.len() * WireGlyph::LEN);
            for glyph in &shaped.glyphs {
                glyphs.extend(
                    WireGlyph { code: glyph.id.code, cluster: glyph.cluster, flags: glyph.flags, adjust: glyph.adjust }
                        .encode(),
                );
            }
        }
        let counts = js_sys::Uint32Array::from(&counts[..]);
        let glyphs = js_sys::Float32Array::from(&glyphs[..]);
        js_sys::Array::of2(&counts, &glyphs)
    }

    /// Rasterizes and SDF-transforms a batch of glyph codes in one Wasm call,
    /// returning `[metrics: Float64Array, bitmaps: Uint8Array]` with a
    /// [`WireMetrics`] record per glyph and all bitmaps concatenated.
    #[wasm_bindgen(js_name = rasterizeSdfBatch)]
    pub fn rasterize_sdf_batch(&self, codes: &[u16]) -> js_sys::Array {
        encode_batch(codes.iter().map(|&code| self.shaper.rasterize_glyph(GlyphID::with_type(code, self.font))))
    }

    /// Rasterizes a batch of color glyphs at per-request physical scale
    /// buckets (`1`, `2`, `4`, or `8`). Any glyph that falls back to a
    /// monochrome outline is SDF-transformed.
    #[wasm_bindgen(js_name = rasterizeColorBatch)]
    pub fn rasterize_color_batch(&self, codes: &[u16], scales: &[u8]) -> js_sys::Array {
        encode_batch(
            codes
                .iter()
                .zip(scales)
                .map(|(&code, &scale)| self.shaper.rasterize_color_glyph(GlyphID::with_type(code, self.font), scale)),
        )
    }
}

fn encode_batch(glyphs: impl ExactSizeIterator<Item = Glyph>) -> js_sys::Array {
    let mut metrics = Vec::with_capacity(glyphs.len() * WireMetrics::LEN);
    let mut bitmaps = Vec::new();
    let mut scratch = SdfScratch::default();
    for glyph in glyphs {
        let glyph = to_sdf_with(glyph, &mut scratch);
        metrics.extend(WireMetrics { metrics: glyph.metrics, bitmap: glyph.bitmap.size() }.encode());
        bitmaps.extend_from_slice(glyph.bitmap.data());
    }
    let metrics = js_sys::Float64Array::from(&metrics[..]);
    let bitmaps = js_sys::Uint8Array::from(&bitmaps[..]);
    js_sys::Array::of2(&metrics, &bitmaps)
}
