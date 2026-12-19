//! A font face that the map shapes text with and draws glyphs from.

use std::sync::{Arc, OnceLock};

use skrifa::{Font, GlyphId, HintOptions, ScalerFont};

use crate::text::glyph::{FontData, Glyph, GlyphID};

/// The size glyphs are drawn and shaped at, in pixels per em.
pub(crate) const SDF_FONT_SIZE: i32 = 24;

#[derive(Clone)]
pub(crate) struct Face {
    /// The font at its weight (`weight::REGULAR_WEIGHT`, unless
    /// made at another weight), or `None` when the data
    /// holds no font this can read or the font maps no characters.
    font: Option<Font>,
    /// The hinted glyph loader at `SDF_FONT_SIZE`, made on first use.
    scaler: Arc<OnceLock<ScalerFont>>,
    /// The outlines from CoreText, at the face's weight, of a system font
    /// whose outlines are in a format the map doesn't read.
    #[cfg(all(target_vendor = "apple", feature = "system-fonts"))]
    core_text_outlines: Option<crate::text::system_fonts::apple::Outlines>,
}

impl Face {
    /// Opens a face on `font_data`: an SFNT font or collection, or a WOFF or
    /// WOFF2 file. Its character map is a Unicode, symbol or Mac Roman
    /// `cmap` subtable; a font with none of those, such as a bare CFF font,
    /// isn't valid.
    ///
    /// The face reads `font_data` instead of copying it, unless it is a WOFF
    /// or WOFF2 file: then it reads the font decoded from it, and isn't valid
    /// when that fails. A variable font is at the OpenType `weight` within
    /// its `wght` axis, and italic (`ital` or `slnt`) when `italic` is set.
    /// Its outlines come from CoreText where `font_data` says so.
    pub(crate) fn new(font_data: impl Into<FontData>, weight: f32, italic: bool) -> Self {
        let data = crate::text::woff::to_sfnt(font_data.into()).ok();
        let font = data
            .as_ref()
            .and_then(|data| Font::new(data.shared(), data.face_index()))
            .filter(|font| font.charmap().has_unicode());
        #[cfg(all(target_vendor = "apple", feature = "system-fonts"))]
        let core_text_outlines =
            font.as_ref().zip(data.as_ref().and_then(FontData::core_text_outlines)).map(|(font, outlines)| {
                crate::text::system_fonts::apple::Outlines::new(outlines, crate::text::weight::on_axis(font, weight))
            });
        let variations = data.as_ref().map_or(&[][..], FontData::variations);
        Face {
            font: font.map(|font| crate::text::weight::with_variations(font, weight, italic, variations)),
            scaler: Arc::default(),
            #[cfg(all(target_vendor = "apple", feature = "system-fonts"))]
            core_text_outlines,
        }
    }

    #[must_use]
    pub(crate) fn is_valid(&self) -> bool {
        self.font.is_some()
    }

    /// The font at the face's weight, `None` when not valid.
    #[must_use]
    pub(crate) fn font(&self) -> Option<&Font> {
        self.font.as_ref()
    }

    /// The hinted glyph loader of a valid face: the font's own hinting, or
    /// the autohinter for a font that has none.
    pub(crate) fn scaler(&self) -> Option<&ScalerFont> {
        let font = self.font.as_ref()?;
        Some(
            self.scaler
                .get_or_init(|| ScalerFont::hinted(font.clone(), SDF_FONT_SIZE as f32, HintOptions::auto_fallback())),
        )
    }

    /// The index of the glyph the font maps `c` to, if the map can draw it:
    /// a glyph other than `.notdef`, whose index fits a glyph ID and whose
    /// outline the map reads, or CoreText draws.
    pub(crate) fn glyph_of(&self, c: char) -> Option<u16> {
        let glyph = self.font()?.charmap().map_unicode(c)?;
        let index = u16::try_from(glyph.to_u32()).ok().filter(|&index| index != 0)?;
        #[cfg(all(target_vendor = "apple", feature = "system-fonts"))]
        if let Some(outlines) = &self.core_text_outlines {
            return outlines.has_glyph(index).then_some(index);
        }
        self.scaler()?.outline(GlyphId::new(u32::from(index)))?;
        Some(index)
    }

    /// The outlines from CoreText, if the face's outlines come from there.
    #[cfg(all(target_vendor = "apple", feature = "system-fonts"))]
    pub(crate) fn core_text_outlines(&self) -> Option<&crate::text::system_fonts::apple::Outlines> {
        self.core_text_outlines.as_ref()
    }

    #[must_use]
    pub(crate) fn rasterize_glyph(&self, glyph: GlyphID) -> Glyph {
        crate::text::rasterize::rasterize_glyph(self, glyph)
    }
}

/// A font file, opened to find which characters the map can draw from it.
#[cfg(all(feature = "system-fonts", not(target_family = "wasm")))]
#[derive(Clone)]
pub(crate) struct FontFile {
    face: Face,
}

#[cfg(all(feature = "system-fonts", not(target_family = "wasm")))]
impl FontFile {
    /// The font in `data`, as a font face reads it: `None` when it isn't a
    /// font the map can draw.
    #[must_use]
    pub(crate) fn new(data: FontData) -> Option<Self> {
        // Which characters a font draws doesn't depend on its weight or style.
        let face = Face::new(data, crate::text::weight::REGULAR_WEIGHT, false);
        face.is_valid().then_some(FontFile { face })
    }

    /// Whether the map can draw `c` from the font: the font maps it to a
    /// glyph whose outline the map reads, or CoreText draws. A font whose
    /// outlines are in a format neither reads has none.
    #[must_use]
    pub(crate) fn has_char(&self, c: char) -> bool {
        self.face.glyph_of(c).is_some()
    }
}

#[cfg(all(feature = "system-fonts", not(target_family = "wasm")))]
impl std::fmt::Debug for FontFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FontFile").finish_non_exhaustive()
    }
}
