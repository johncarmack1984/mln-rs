// What GlyphStore shapes and rasterizes font files with: `Shaper`
// behind a trait, so that a host can load it elsewhere.
//
// Natively, and for any build with the `font-face-shaper` feature, the
// engine is `Shaper` in-process, ready at once. The browser build
// (examples/web) turns the feature off, which leaves HarfRust, skrifa and
// the glyph rasterizer out of its module, and sets an engine that loads them
// as a second wasm module the first time a style declares font faces
// (ffi/web-shaper).

use std::sync::Arc;

use crate::text::glyph::{FontData, FontPalette, Glyph, GlyphFont, GlyphID, PaletteIndices};
use crate::text::{ShapeDirection, ShapedText};

/// Settings shared by all text shaped and drawn with a font face.
#[derive(Clone, Debug, PartialEq, Eq, mln_wire::Wire)]
pub struct FontFaceLoadOptions {
    pub weight: u16,
    pub italic: bool,
    pub features: Vec<([u8; 4], u32)>,
    pub variations: Vec<mln_style::font_face::FontVariation>,
    pub palette: FontPalette,
    pub palette_overrides: Vec<(u16, [u8; 4])>,
}

impl Default for FontFaceLoadOptions {
    fn default() -> Self {
        FontFaceLoadOptions {
            weight: crate::text::weight::REGULAR_WEIGHT as u16,
            italic: false,
            features: Vec::new(),
            variations: Vec::new(),
            palette: FontPalette::default(),
            palette_overrides: Vec::new(),
        }
    }
}

/// Completion callback delivering an asynchronously loaded or upgraded shaper
/// on the render thread.
pub type ShaperCallback = Box<dyn FnOnce(Option<Box<dyn FontFaceShaper>>)>;

/// A font file loaded for shaping: what `Shaper` does for `GlyphStore`.
pub trait FontFaceShaper {
    /// Appends the glyphs of `text`, one run of one direction in logical
    /// order, in visual order, and their positions, with the forms the font
    /// draws for `language`, a BCP 47 tag (`Shaper::shape`).
    fn shape(&self, text: &[char], direction: ShapeDirection, language: Option<&str>, shaped: &mut ShapedText);

    /// The glyph the font maps `c` to, unshaped: `None` unless it has one
    /// that the shaper can draw.
    fn glyph_of(&self, c: char) -> Option<GlyphID>;

    /// Whether `glyph` is a color glyph (`COLR`, `sbix`, or `CBDT`).
    fn is_color_glyph(&self, _glyph: GlyphID) -> bool {
        false
    }

    /// The subset of newly encountered glyphs that need scale-specific bitmaps.
    fn color_glyphs(&self, ids: &[GlyphID]) -> Vec<GlyphID> {
        ids.iter().copied().filter(|&id| self.is_color_glyph(id)).collect()
    }

    /// Rasterizes a batch of color glyph requests `(glyph, scale)` into
    /// premultiplied RGBA bitmaps at each request's physical scale bucket
    /// (`1, 2, 4, 8`). Any glyph that falls back to a monochrome outline is
    /// SDF-transformed so the caller can route it directly to the alpha atlas.
    fn rasterize_color_batch(&self, requests: &[(GlyphID, u8)]) -> Vec<Glyph> {
        self.rasterize_sdf_batch(&requests.iter().map(|&(id, _)| id).collect::<Vec<_>>())
    }

    /// Hosts with COLR support can retain coverage for selected CPAL entries.
    /// Other hosts keep the font's fixed colors.
    fn rasterize_palette_batch(&self, requests: &[(GlyphID, u8, PaletteIndices)]) -> Vec<Glyph> {
        self.rasterize_color_batch(&requests.iter().map(|&(id, scale, _)| (id, scale)).collect::<Vec<_>>())
    }

    /// Shapes a batch of `(text, direction)` runs in `language` in one call,
    /// returning one [`ShapedText`] per run in the same order.
    fn shape_batch(&self, runs: &[(&[char], ShapeDirection)], language: Option<&str>) -> Vec<ShapedText> {
        runs.iter()
            .map(|&(text, direction)| {
                let mut shaped = ShapedText::default();
                self.shape(text, direction, language, &mut shaped);
                shaped
            })
            .collect()
    }

    /// Returns one atlas-ready [`Glyph`] per entry in order. Monochrome
    /// glyphs are signed distance fields. Color glyphs use their default scale.
    fn rasterize_sdf_batch(&self, glyphs: &[GlyphID]) -> Vec<Glyph>;

    /// Whether this face should be upgraded to a fuller shaper before shaping
    /// `text` in `direction` and `language` (for example when a browser canvas
    /// fast-path face meets RTL, vertical text, complex scripts, combining
    /// marks, or language-dependent `GSUB` forms).
    fn needs_upgrade(&self, _text: &[char], _direction: ShapeDirection, _language: Option<&str>) -> bool {
        false
    }

    /// Asynchronously upgrades this face to a fuller shaper and delivers the
    /// replacement (or `None` on failure) to `done` on the render thread.
    fn upgrade_async(&self, done: ShaperCallback) {
        done(None);
    }
}

/// Loads font files as `FontFaceShaper`s.
pub trait FontFaceEngine: Send + Sync {
    /// Loads a font synchronously, a variable font at the OpenType `weight` and
    /// `italic` style: `None` when `data` isn't a font the engine can read or
    /// the engine only loads asynchronously via [`load_async`](Self::load_async).
    fn load(&self, _font: GlyphFont, _data: FontData, _weight: u16, _italic: bool) -> Option<Box<dyn FontFaceShaper>> {
        None
    }

    /// Loads a font with style and `CPAL` palette options. Defaults to
    /// [`load`](Self::load).
    fn load_with_options(
        &self,
        font: GlyphFont,
        data: FontData,
        options: &FontFaceLoadOptions,
    ) -> Option<Box<dyn FontFaceShaper>> {
        self.load(font, data, options.weight, options.italic)
    }

    /// Whether [`load_background`](Self::load_background) can decode and open
    /// font files on a worker thread off the render thread.
    fn supports_background_load(&self) -> bool {
        false
    }

    /// Decodes and opens a font file on a worker thread. Only called when
    /// [`supports_background_load`](Self::supports_background_load) is `true`.
    fn load_background(
        &self,
        _font: GlyphFont,
        _data: FontData,
        _weight: u16,
        _italic: bool,
    ) -> Option<Arc<dyn FontFaceShaper + Send + Sync>> {
        None
    }

    /// Decodes and opens a font file on a worker thread with style and `CPAL`
    /// palette options. Defaults to [`load_background`](Self::load_background).
    fn load_background_with_options(
        &self,
        font: GlyphFont,
        data: FontData,
        options: &FontFaceLoadOptions,
    ) -> Option<Arc<dyn FontFaceShaper + Send + Sync>> {
        self.load_background(font, data, options.weight, options.italic)
    }

    /// Whether this engine loads individual font faces asynchronously via
    /// [`load_async`](Self::load_async).
    fn supports_async_load(&self) -> bool {
        false
    }

    /// Asynchronously opens a font file and delivers the shaper (or `None` if
    /// unreadable) to `done` on the render thread. Only called when
    /// [`supports_async_load`](Self::supports_async_load) is `true`.
    fn load_async(&self, _font: GlyphFont, _data: FontData, _options: FontFaceLoadOptions, done: ShaperCallback) {
        done(None);
    }
}

/// The engine of a renderer that wasn't given one
/// (`Renderer::set_font_face_engine`): `Shaper` with the
/// `font-face-shaper` feature, else one that loads nothing.
#[cfg(feature = "font-face-shaper")]
#[must_use]
pub fn default_engine() -> Arc<dyn FontFaceEngine> {
    Arc::new(in_process::ShaperEngine)
}

/// Without the shaper, a style's font faces load nothing until a host sets
/// an engine: their text is left out, as for a font file that fails to
/// parse.
#[cfg(not(feature = "font-face-shaper"))]
#[must_use]
pub(crate) fn default_engine() -> Arc<dyn FontFaceEngine> {
    struct NoEngine;
    impl FontFaceEngine for NoEngine {}
    Arc::new(NoEngine)
}

#[cfg(feature = "font-face-shaper")]
mod in_process {
    use std::sync::Arc;

    use super::{FontFaceEngine, FontFaceLoadOptions, FontFaceShaper};
    use crate::text::glyph::{DEFAULT_COLOR_SCALE, FontData, Glyph, GlyphFont, GlyphID, PaletteIndices};
    use crate::text::{ShapeDirection, ShapedText, Shaper};

    /// `Shaper` in this thread.
    pub(super) struct ShaperEngine;

    fn open(font: GlyphFont, data: FontData, options: &FontFaceLoadOptions) -> Option<Shaper> {
        let shaper = Shaper::with_options(font, data, options);
        shaper.valid().then_some(shaper)
    }

    impl FontFaceEngine for ShaperEngine {
        fn load(&self, font: GlyphFont, data: FontData, weight: u16, italic: bool) -> Option<Box<dyn FontFaceShaper>> {
            self.load_with_options(font, data, &FontFaceLoadOptions { weight, italic, ..Default::default() })
        }

        fn load_with_options(
            &self,
            font: GlyphFont,
            data: FontData,
            options: &FontFaceLoadOptions,
        ) -> Option<Box<dyn FontFaceShaper>> {
            Some(Box::new(open(font, data, options)?))
        }

        fn supports_background_load(&self) -> bool {
            true
        }

        fn load_background(
            &self,
            font: GlyphFont,
            data: FontData,
            weight: u16,
            italic: bool,
        ) -> Option<Arc<dyn FontFaceShaper + Send + Sync>> {
            self.load_background_with_options(font, data, &FontFaceLoadOptions { weight, italic, ..Default::default() })
        }

        fn load_background_with_options(
            &self,
            font: GlyphFont,
            data: FontData,
            options: &FontFaceLoadOptions,
        ) -> Option<Arc<dyn FontFaceShaper + Send + Sync>> {
            Some(Arc::new(open(font, data, options)?))
        }
    }

    impl FontFaceShaper for Shaper {
        fn shape(&self, text: &[char], direction: ShapeDirection, language: Option<&str>, shaped: &mut ShapedText) {
            Shaper::shape(self, text, direction, language, shaped);
        }

        fn glyph_of(&self, c: char) -> Option<GlyphID> {
            Shaper::glyph_of(self, c)
        }

        fn is_color_glyph(&self, glyph: GlyphID) -> bool {
            Shaper::is_color_glyph(self, glyph)
        }

        fn rasterize_sdf_batch(&self, glyphs: &[GlyphID]) -> Vec<Glyph> {
            glyphs.iter().map(|&id| self.atlas_glyph(id, DEFAULT_COLOR_SCALE)).collect()
        }

        fn rasterize_color_batch(&self, requests: &[(GlyphID, u8)]) -> Vec<Glyph> {
            requests.iter().map(|&(id, scale)| self.atlas_glyph(id, scale)).collect()
        }

        fn rasterize_palette_batch(&self, requests: &[(GlyphID, u8, PaletteIndices)]) -> Vec<Glyph> {
            requests.iter().map(|&(id, scale, palette)| self.palette_glyph(id, scale, palette)).collect()
        }
    }
}
