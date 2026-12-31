//! A font face that the map shapes text with and draws glyphs from.

use std::sync::Arc;

use skrifa::font::glyph::color::PaletteType;
use skrifa::font::glyph::outline::{DrawOptions, OutlineGlyph, PathContourStart};
use skrifa::raw::types::Fixed;
use skrifa::{DrawMemory, Font, GlyphId, PathSink};

use crate::text::glyph::{FontData, FontPalette};

/// The size glyphs are drawn and shaped at, in pixels per em.
pub(crate) const SDF_FONT_SIZE: i32 = 24;

#[derive(Clone)]
pub(crate) struct Face {
    /// The font at its weight (`weight::REGULAR_WEIGHT`, unless
    /// made at another weight), or `None` when the data
    /// holds no font this can read or the font maps no characters.
    font: Option<Font>,
    has_bitmap_strikes: bool,
    /// Resolved OpenType `CPAL` palette (unpremultiplied sRGBA) after applying
    /// `FontPalette` selection and any per-index overrides. Empty if the font
    /// has no `CPAL` table.
    resolved_palette: Arc<[[u8; 4]]>,
    #[cfg(all(target_vendor = "apple", feature = "system-fonts"))]
    core_text_outlines: Option<crate::text::system_fonts::apple::Outlines>,
}

/// Resolves `palette` and `overrides` against `font`'s `CPAL` table into a
/// contiguous slice of unpremultiplied sRGBA `[r, g, b, a]` colors.
fn resolve_cpal_palette(font: &Font, palette: FontPalette, overrides: &[(u16, [u8; 4])]) -> Arc<[[u8; 4]]> {
    let palettes = font.palettes();
    let selected = match palette {
        FontPalette::Index(idx) => palettes.get(u32::from(idx)).or_else(|| palettes.get(0)),
        FontPalette::Light => palettes
            .iter()
            .find(|p| p.palette_type().is_some_and(|t| t.contains(PaletteType::USABLE_WITH_LIGHT_BACKGROUND)))
            .or_else(|| palettes.get(0)),
        FontPalette::Dark => palettes
            .iter()
            .find(|p| p.palette_type().is_some_and(|t| t.contains(PaletteType::USABLE_WITH_DARK_BACKGROUND)))
            .or_else(|| palettes.get(0)),
    };
    let Some(selected) = selected else {
        return Arc::from([]);
    };
    let mut colors: Vec<[u8; 4]> = selected.colors().iter().map(|c| [c.red, c.green, c.blue, c.alpha]).collect();
    for &(index, rgba) in overrides {
        if let Some(slot) = colors.get_mut(usize::from(index)) {
            *slot = rgba;
        }
    }
    Arc::from(colors)
}

impl Face {
    #[cfg(test)]
    pub(crate) fn new(font_data: impl Into<FontData>, weight: f32, italic: bool) -> Self {
        Face::with_palette(font_data, weight, italic, FontPalette::default(), &[])
    }

    /// Opens a face on `font_data` with explicit `CPAL` palette selection and
    /// per-index sRGBA color overrides.
    pub(crate) fn with_palette(
        font_data: impl Into<FontData>,
        weight: f32,
        italic: bool,
        palette: FontPalette,
        palette_overrides: &[(u16, [u8; 4])],
    ) -> Self {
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
        let font = font.map(|font| crate::text::weight::with_variations(font, weight, italic, variations));
        let resolved_palette =
            font.as_ref().map_or_else(|| Arc::from([]), |font| resolve_cpal_palette(font, palette, palette_overrides));
        Face {
            has_bitmap_strikes: font.as_ref().is_some_and(|font| font.bitmap_strikes().source().is_some()),
            font,
            resolved_palette,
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

    /// Resolved `CPAL` palette colors (unpremultiplied sRGBA) with any
    /// face-level overrides applied.
    #[must_use]
    pub(crate) fn resolved_palette(&self) -> &[[u8; 4]] {
        &self.resolved_palette
    }

    /// Linear horizontal advance at `SDF_FONT_SIZE`.
    #[must_use]
    pub(crate) fn h_advance(&self, id: GlyphId) -> Option<f32> {
        let font = self.font.as_ref()?;
        Some(font.glyph_metrics().scaled_f32(SDF_FONT_SIZE as f32).h_advance(id))
    }

    /// Draws the unhinted outline at `SDF_FONT_SIZE` directly through
    /// `read_fonts`, bypassing `skrifa::ScalerFont` so hinting engines are not
    /// linked.
    pub(crate) fn draw_unhinted(&self, id: GlyphId, sink: &mut impl PathSink) -> Option<f32> {
        let font = self.font.as_ref()?;
        let outline = font.outline_glyphs().get(id)?;
        let options = DrawOptions { ppem: Some(SDF_FONT_SIZE as f32), contour_start: PathContourStart::ScanBackward };
        let metrics = outline.draw(&options, DrawMemory::Scratch, sink).ok()?;
        let mut h_advance = metrics.h_advance;
        if let (None, OutlineGlyph::Cff(charstring)) = (h_advance, &outline) {
            let advance = font.glyph_metrics().h_advance_exact(id).round();
            let advance = Fixed::from_i32(advance.to_i32());
            let transform = charstring.cff_font().transform(charstring.subfont(), options.ppem);
            h_advance = Some(transform.transform_h_metric(advance).to_f32());
        }
        if let OutlineGlyph::Cff(_) = outline {
            h_advance = h_advance.filter(|advance| *advance >= 0.0);
        }
        Some(h_advance.unwrap_or(0.0))
    }

    /// Whether `index` is a color glyph (`COLRv0`, `COLRv1`, `sbix`, or
    /// `CBDT`/`CBLC`).
    #[must_use]
    pub(crate) fn is_color_glyph(&self, index: u16) -> bool {
        let Some(font) = self.font() else {
            return false;
        };
        let id = GlyphId::new(u32::from(index));
        if !self.resolved_palette.is_empty() && font.color_glyphs().get(id).is_some() {
            return true;
        }
        self.has_bitmap_strikes && crate::text::colr::select_color_bitmap(font, id, None).is_some()
    }

    /// The index of the glyph the font maps `c` to, if the map can draw it:
    /// a glyph other than `.notdef`, whose index fits a glyph ID and whose
    /// color paint graph, color bitmap strike, or outline the map reads, or
    /// CoreText draws.
    pub(crate) fn glyph_of(&self, c: char) -> Option<u16> {
        let glyph = self.font()?.charmap().map_unicode(c)?;
        let index = u16::try_from(glyph.to_u32()).ok().filter(|&index| index != 0)?;
        if self.is_color_glyph(index) {
            return Some(index);
        }
        #[cfg(all(target_vendor = "apple", feature = "system-fonts"))]
        if let Some(outlines) = &self.core_text_outlines {
            return outlines.has_glyph(index).then_some(index);
        }
        self.font()?.outline_glyphs().get(GlyphId::new(u32::from(index)))?;
        Some(index)
    }

    /// The outlines from CoreText, if the face's outlines come from there.
    #[cfg(all(target_vendor = "apple", feature = "system-fonts"))]
    pub(crate) fn core_text_outlines(&self) -> Option<&crate::text::system_fonts::apple::Outlines> {
        self.core_text_outlines.as_ref()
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
        let face = Face::with_palette(data, crate::text::weight::REGULAR_WEIGHT, false, FontPalette::default(), &[]);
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
