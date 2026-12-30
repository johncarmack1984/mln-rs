// Text shapes with HarfRust on the face's font, with its own character map
// and advances, at 24 px in 26.6 fixed point, in the language it's given
// (the font's default forms without one), and:
// - the font's tables, including the AAT ones (morx, kerx, trak and the
//   rest) and `kern`: some system fonts, like Apple's Tibetan font Kailasa,
//   shape only through `morx`;
// - the glyph extents of the face's outlines, which a font without mark
//   positioning of its own stacks its marks around their bases with.
// Shaping and drawing use the same variable font instance.

#[cfg(feature = "font-face-shaper")]
use std::cell::Cell;
#[cfg(feature = "font-face-shaper")]
use std::ops::Range;
#[cfg(feature = "font-face-shaper")]
use std::sync::Arc;

#[cfg(feature = "font-face-shaper")]
use harfrust::{Buffer, Direction, Feature, Language, Script, ShapeOptions, ShapePlan, ShaperFont, Tag};
#[cfg(feature = "font-face-shaper")]
use parking_lot::Mutex;
#[cfg(feature = "font-face-shaper")]
use smallvec::SmallVec;
#[cfg(feature = "font-face-shaper")]
use unicode_properties::{GeneralCategory, UnicodeGeneralCategory};
#[cfg(feature = "font-face-shaper")]
use unicode_segmentation::UnicodeSegmentation;

#[cfg(feature = "font-face-shaper")]
use crate::lru::Lru;
#[cfg(feature = "font-face-shaper")]
use crate::text::face::{Face, SDF_FONT_SIZE};
#[cfg(feature = "font-face-shaper")]
use crate::text::font_face_engine::FontFaceLoadOptions;
use crate::text::glyph::GlyphID;
#[cfg(feature = "font-face-shaper")]
use crate::text::glyph::{FontData, FontPalette, Glyph, GlyphFont, PaletteIndices};

/// Where a shaped glyph goes, in pixels at 24 px: its offset from the pen,
/// and how far it moves the pen. A glyph shaped top to bottom has no offset,
/// and its advance is down the line: the layout stands it upright in its em
/// box.
#[derive(Clone, Copy, PartialEq, Debug, Default, mln_wire::Wire)]
pub struct GlyphAdjust {
    pub x_offset: f32,
    pub y_offset: f32,
    pub advance: f32,
}

impl GlyphAdjust {
    #[must_use]
    pub fn new(x_offset: f32, y_offset: f32, advance: f32) -> Self {
        GlyphAdjust { x_offset, y_offset, advance }
    }
}

/// The direction a run of text shapes in.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ShapeDirection {
    LeftToRight,
    RightToLeft,
    /// Upright down a vertical line, with the font's vertical forms.
    TopToBottom,
}

impl ShapeDirection {
    /// The horizontal direction: right to left if `rtl`.
    #[must_use]
    pub fn horizontal(rtl: bool) -> Self {
        if rtl { ShapeDirection::RightToLeft } else { ShapeDirection::LeftToRight }
    }

    /// The direction as a number, for a boundary that passes numbers, such
    /// as the browser build's shaper module's: [`ShapeDirection::from_code`]
    /// reads it back.
    #[must_use]
    pub const fn code(self) -> u8 {
        match self {
            ShapeDirection::LeftToRight => 0,
            ShapeDirection::RightToLeft => 1,
            ShapeDirection::TopToBottom => 2,
        }
    }

    /// The direction [`ShapeDirection::code`] numbered `code`, if any.
    #[must_use]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(ShapeDirection::LeftToRight),
            1 => Some(ShapeDirection::RightToLeft),
            2 => Some(ShapeDirection::TopToBottom),
            _ => None,
        }
    }
}

/// Flags from HarfRust describing how a shaped glyph interacts with breaks.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, mln_wire::Wire)]
pub struct GlyphFlags(u8);

impl GlyphFlags {
    pub const NONE: Self = Self(0);
    /// Breaking before this glyph's cluster may change shaping on either side.
    pub const UNSAFE_TO_BREAK: Self = Self(1 << 0);

    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    #[must_use]
    pub const fn from_bits(bits: u8) -> Self {
        Self(bits & Self::UNSAFE_TO_BREAK.0)
    }

    #[must_use]
    pub const fn unsafe_to_break(self) -> bool {
        (self.0 & Self::UNSAFE_TO_BREAK.0) != 0
    }

    #[cfg(feature = "font-face-shaper")]
    #[must_use]
    fn from_harfrust(flags: harfrust::GlyphFlags) -> Self {
        if flags.is_unsafe_to_break() { Self::UNSAFE_TO_BREAK } else { Self::NONE }
    }
}

/// One shaped glyph, where it goes, which logical character cluster it came
/// from, and HarfRust's break/shaping flags.
#[derive(Clone, Copy, PartialEq, Debug, Default, mln_wire::Wire)]
pub struct ShapedGlyph {
    pub id: GlyphID,
    /// Index of the first logical `char` in the shaped run that produced
    /// this glyph's cluster (clamped to `u16::MAX`).
    pub cluster: u16,
    pub flags: GlyphFlags,
    pub adjust: GlyphAdjust,
}

const _: () = assert!(size_of::<ShapedGlyph>() == 20);

/// Shaped text: its glyphs in visual order, where each goes, and each glyph's
/// logical cluster and shaping flags.
#[derive(Clone, Debug, Default, PartialEq, mln_wire::Wire)]
pub struct ShapedText {
    pub glyphs: Vec<ShapedGlyph>,
}

impl ShapedText {
    #[must_use]
    pub fn len(&self) -> usize {
        self.glyphs.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.glyphs.is_empty()
    }

    /// Whether any shaped glyph is `.notdef` (glyph index 0).
    #[must_use]
    pub fn has_missing_glyph(&self) -> bool {
        self.glyphs.iter().any(|glyph| glyph.id.code == 0)
    }

    /// Shifts every glyph's logical cluster index by `offset`, saturating at
    /// `u16::MAX`.
    pub fn offset_clusters(&mut self, offset: usize) {
        if offset == 0 {
            return;
        }
        let offset = offset.min(usize::from(u16::MAX)) as u16;
        for glyph in &mut self.glyphs {
            glyph.cluster = glyph.cluster.saturating_add(offset);
        }
    }
}

#[cfg(feature = "font-face-shaper")]
thread_local! {
    /// Reusable HarfRust buffer so shaping avoids per-run allocations.
    static SHAPE_BUFFER: Cell<(Buffer, String)> = Cell::new((Buffer::new(), String::new()));
}

/// The script of `c`, as an ISO 15924 tag. Combining marks inherit the
/// script of their bases, regardless of their own script. Uses the Unicode
/// version of HarfRust's own tables.
#[cfg(feature = "font-face-shaper")]
#[must_use]
pub(crate) fn unicode_script(c: char) -> [u8; 4] {
    if c.general_category() == GeneralCategory::NonspacingMark {
        return Script::INHERITED.tag().to_be_bytes();
    }
    harfrust::unicode::script(u32::from(c)).tag().to_be_bytes()
}

/// Shape plans by script tag, direction and language.
#[cfg(feature = "font-face-shaper")]
type ShapePlans = Lru<([u8; 4], ShapeDirection, Option<Language>), Arc<ShapePlan>>;

/// A font file that shapes text with HarfRust and draws its glyphs.
#[cfg(feature = "font-face-shaper")]
pub struct Shaper {
    font: GlyphFont,
    face: Face,
    features: Box<[Feature]>,
    /// Shape plans, cached per segment properties (script, direction and
    /// language).
    plans: Mutex<ShapePlans>,
}

#[cfg(feature = "font-face-shaper")]
impl Shaper {
    /// A shaper for the font in `data`, whose glyphs are of `font`. It
    /// keeps `data` instead of copying it.
    pub fn new(font: GlyphFont, data: impl Into<FontData>) -> Self {
        Shaper::at_weight(font, data, crate::text::weight::REGULAR_WEIGHT)
    }

    /// [`Shaper::new`], with a variable font at the OpenType `weight` within
    /// its `wght` axis rather than at regular weight.
    pub fn at_weight(font: GlyphFont, data: impl Into<FontData>, weight: f32) -> Self {
        Shaper::at_style(font, data, weight, false)
    }

    /// [`Shaper::new`], with a variable font at the OpenType `weight` within
    /// its `wght` axis and italic (`ital` or `slnt`) when `italic` is set.
    pub fn at_style(font: GlyphFont, data: impl Into<FontData>, weight: f32, italic: bool) -> Self {
        Shaper::with_palette(font, data, weight, italic, FontPalette::default(), &[])
    }

    /// Opens the same font instance for shaping and rasterization.
    #[must_use]
    pub fn with_options(font: GlyphFont, mut data: FontData, options: &FontFaceLoadOptions) -> Self {
        if !options.variations.is_empty() {
            data = data.with_variations(options.variations.clone());
        }
        let mut shaper = Self::with_palette(
            font,
            data,
            f32::from(options.weight),
            options.italic,
            options.palette,
            &options.palette_overrides,
        );
        shaper.features =
            options.features.iter().map(|&(tag, value)| Feature::new(Tag::new(&tag), value, ..)).collect();
        shaper
    }

    /// [`Shaper::at_style`] with an explicit OpenType `CPAL` `palette` and
    /// per-index sRGBA `palette_overrides`.
    pub fn with_palette(
        font: GlyphFont,
        data: impl Into<FontData>,
        weight: f32,
        italic: bool,
        palette: FontPalette,
        palette_overrides: &[(u16, [u8; 4])],
    ) -> Self {
        Shaper {
            font,
            face: Face::with_palette(data, weight, italic, palette, palette_overrides),
            features: Box::default(),
            // A data-driven language can produce a different plan for every label.
            plans: Mutex::new(Lru::with_capacity(256)),
        }
    }

    /// Whether the data is a font the shaper reads.
    #[must_use]
    pub fn valid(&self) -> bool {
        self.face.is_valid()
    }

    /// Whether `glyph` is a color glyph (`COLR`, `sbix`, or `CBDT`).
    #[must_use]
    pub fn is_color_glyph(&self, glyph: GlyphID) -> bool {
        self.face.is_color_glyph(glyph.code)
    }

    /// The glyph the font maps `c` to, unshaped: `None` unless it has one
    /// that the shaper draws, a glyph other than `.notdef` with an outline
    /// or color representation it reads.
    #[must_use]
    pub fn glyph_of(&self, c: char) -> Option<GlyphID> {
        Some(GlyphID::with_type(self.face.glyph_of(c)?, self.font))
    }

    /// A glyph ready for the atlas. Only color bitmaps depend on the
    /// requested scale. Outlines always produce a 32 px/em distance field.
    #[must_use]
    pub fn atlas_glyph(&self, glyph: GlyphID, color_scale: u8) -> Glyph {
        self.palette_glyph(glyph, color_scale, PaletteIndices::default())
    }

    /// Rasterize with coverage channels for the requested palette entries.
    #[must_use]
    pub fn palette_glyph(&self, glyph: GlyphID, color_scale: u8, palette: PaletteIndices) -> Glyph {
        crate::text::rasterize::atlas_glyph(&self.face, glyph, color_scale, palette)
    }

    fn plan(
        &self,
        font: &harfrust::Font,
        script: [u8; 4],
        direction: ShapeDirection,
        language: Option<&Language>,
    ) -> Arc<ShapePlan> {
        let mut plans = self.plans.lock();
        let key = (script, direction, language.cloned());
        if let Some(plan) = plans.get(&key) {
            return Arc::clone(plan);
        }
        let plan =
            Arc::new(ShapePlan::new(font, to_direction(direction), Some(to_script(script)), language, &self.features));
        plans.try_insert(key, Arc::clone(&plan), 1);
        plan
    }

    /// Appends the glyphs of `text`, one run of one direction in logical
    /// order, and where each goes. Glyphs come back in visual order, so a
    /// right-to-left run's glyphs come back reversed.
    ///
    /// `language`, a BCP 47 tag such as "sr" or "zh-Hant", picks the forms
    /// the font draws for that language, such as Serbian Cyrillic's or
    /// Traditional Chinese's. Without it, or for a language the font has no
    /// forms of its own for, the font draws its default forms.
    pub fn shape(&self, text: &[char], direction: ShapeDirection, language: Option<&str>, shaped: &mut ShapedText) {
        struct TextPart {
            range: Range<usize>,
            script: [u8; 4],
        }

        if text.is_empty() {
            return;
        }
        // An invalid font shapes nothing.
        let Some(font) = self.face.font() else {
            return;
        };

        let is_neutral = |script: &[u8; 4]| matches!(script, b"Zyyy" | b"Zinh" | b"Zzzz");
        // Keep punctuation, digits and marks with the preceding script, or
        // the first script for leading neutrals. A ligature can span them.
        let mut text_parts: SmallVec<[TextPart; 4]> = SmallVec::new();
        for (idx, &ch) in text.iter().enumerate() {
            let script = unicode_script(ch);
            match text_parts.last_mut() {
                Some(last) if last.script == script || is_neutral(&script) => last.range.end = idx + 1,
                Some(last) if is_neutral(&last.script) => {
                    last.script = script;
                    last.range.end = idx + 1;
                }
                _ => text_parts.push(TextPart { range: idx..idx + 1, script }),
            }
        }
        if direction == ShapeDirection::RightToLeft {
            if let [part] = text_parts.as_mut_slice()
                && is_neutral(&part.script)
            {
                part.script = *b"Arab";
            }
            // HarfRust returns each part in visual order. The last part is leftmost.
            text_parts.reverse();
        }

        let language = language.and_then(Language::new);
        let shaper_font = ShaperFont::new(font).with_scale(SDF_FONT_SIZE * 64);

        SHAPE_BUFFER.with(|cell| {
            let (mut buffer, mut scratch) = cell.take();
            for text_part in &text_parts {
                buffer.clear();
                buffer.set_direction(to_direction(direction));
                buffer.set_script(Some(to_script(text_part.script)));
                buffer.set_language(language.clone());
                // Assign each UAX #29 extended grapheme cluster its starting
                // logical index so combining marks, Indic conjuncts (GB9c),
                // and ZWJ sequences stay together through shaping. Skip UAX #29
                // when every character in the run is guaranteed standalone.
                let part = &text[text_part.range.clone()];
                if part.iter().all(|&c| is_standalone_grapheme(c)) {
                    for (offset, &c) in part.iter().enumerate() {
                        buffer.push(u32::from(c), (text_part.range.start + offset) as u32);
                    }
                } else {
                    scratch.clear();
                    scratch.extend(part.iter().copied());
                    let mut char_offset = text_part.range.start;
                    for grapheme in scratch.graphemes(true) {
                        let cluster = char_offset as u32;
                        for c in grapheme.chars() {
                            buffer.push(u32::from(c), cluster);
                            char_offset += 1;
                        }
                    }
                }

                let plan = self.plan(font, text_part.script, direction, language.as_ref());
                let options = ShapeOptions::new().plan(Some(&plan)).features(&self.features);
                // hb_shape cannot fail on a valid buffer; HarfRust only fails on
                // plan/buffer mismatches, which cannot happen here.
                if harfrust::shape(&shaper_font, &mut buffer, options).is_err() {
                    continue;
                }

                let glyph_info = buffer.glyph_infos();
                let glyph_pos = buffer.glyph_positions();
                shaped.glyphs.reserve(glyph_info.len());
                for (info, pos) in glyph_info.iter().zip(glyph_pos) {
                    let adjust = if direction == ShapeDirection::TopToBottom {
                        // HarfRust's offsets lead from the glyph's vertical
                        // origin, which the layout doesn't use, and its
                        // vertical advances point up.
                        GlyphAdjust {
                            x_offset: 0.0,
                            y_offset: 0.0,
                            advance: pos.y_advance.wrapping_neg() as f32 / 64.0,
                        }
                    } else {
                        GlyphAdjust {
                            x_offset: pos.x_offset as f32 / 64.0,
                            y_offset: pos.y_offset.wrapping_neg() as f32 / 64.0,
                            advance: pos.x_advance as f32 / 64.0,
                        }
                    };
                    shaped.glyphs.push(ShapedGlyph {
                        id: GlyphID::with_type(info.glyph_id as u16, self.font),
                        cluster: info.cluster.min(u32::from(u16::MAX)) as u16,
                        flags: GlyphFlags::from_harfrust(info.flags()),
                        adjust,
                    });
                }
            }
            cell.set((buffer, scratch));
        });
    }
}

/// Whether `c` has `Grapheme_Cluster_Break=Other`, `InCB=None`, and
/// `Extended_Pictographic=No` so a run made solely of such characters has one
/// UAX #29 grapheme cluster per `char`.
#[cfg(feature = "font-face-shaper")]
fn is_standalone_grapheme(c: char) -> bool {
    (c.is_ascii() && c != '\r')
        || matches!(c, '\u{3041}'..='\u{3096}' | '\u{30A0}'..='\u{30FF}' | '\u{4E00}'..='\u{9FFF}')
}

/// A direction as HarfRust's.
#[cfg(feature = "font-face-shaper")]
fn to_direction(direction: ShapeDirection) -> Direction {
    match direction {
        ShapeDirection::LeftToRight => Direction::LeftToRight,
        ShapeDirection::RightToLeft => Direction::RightToLeft,
        ShapeDirection::TopToBottom => Direction::TopToBottom,
    }
}

/// A script tag as a HarfRust script.
#[cfg(feature = "font-face-shaper")]
fn to_script(tag: [u8; 4]) -> Script {
    Script::from_iso15924_tag(Tag::new(&tag)).unwrap_or(Script::UNKNOWN)
}

#[cfg(test)]
#[cfg(feature = "font-face-shaper")]
mod tests {
    use super::*;

    #[test]
    fn script_segmentation_classifies_characters() {
        assert_eq!(&unicode_script('a'), b"Latn");
        assert_eq!(&unicode_script(' '), b"Zyyy");
        assert_eq!(&unicode_script('\u{0301}'), b"Zinh");
        assert_eq!(&unicode_script('\u{0941}'), b"Zinh"); // Devanagari vowel sign U (Mn)
        assert_eq!(&unicode_script('\u{0627}'), b"Arab");
        assert_eq!(&unicode_script('\u{4E2D}'), b"Hani");
        assert_eq!(&unicode_script('\u{AC00}'), b"Hang");
        assert_eq!(&unicode_script('\u{20000}'), b"Hani"); // CJK Extension B
        assert_eq!(&unicode_script('\u{1F600}'), b"Zyyy");
    }

    #[test]
    fn standalone_grapheme_fast_path_matches_uax29() {
        let mut pair = String::with_capacity(8);
        for c in ('\u{0}'..='\u{9FFF}').filter(|&c| is_standalone_grapheme(c)) {
            pair.clear();
            pair.push('a');
            pair.push(c);
            assert_eq!(pair.graphemes(true).count(), 2, "U+{:04X} merged with preceding char", u32::from(c));
            pair.clear();
            pair.push(c);
            pair.push('\n');
            assert_eq!(pair.graphemes(true).count(), 2, "U+{:04X} merged with following LF", u32::from(c));
        }
    }
}
