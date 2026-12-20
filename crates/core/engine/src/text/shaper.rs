// Text shapes with HarfRust on the face's font, with its own character map
// and advances, at 24 px in 26.6 fixed point, in the language it's given
// (the font's default forms without one), and:
// - the font's tables, including the AAT ones (morx, kerx, trak and the
//   rest) and `kern`: some system fonts, like Apple's Tibetan font Kailasa,
//   shape only through `morx`;
// - the glyph extents of the face's outlines, which a font without mark
//   positioning of its own stacks its marks around their bases with.
// A variable font shapes at its weight (regular unless made
// `Shaper::at_weight`), with its GSUB/GPOS feature variations.

#[cfg(feature = "font-face-shaper")]
use std::cell::Cell;
#[cfg(feature = "font-face-shaper")]
use std::ops::Range;
#[cfg(feature = "font-face-shaper")]
use std::sync::Arc;

#[cfg(feature = "font-face-shaper")]
use harfrust::{Buffer, Direction, Language, Script, ShapeOptions, ShapePlan, ShaperFont, Tag};
#[cfg(feature = "font-face-shaper")]
use mln_style::hash::HashMap;
#[cfg(feature = "font-face-shaper")]
use parking_lot::Mutex;
#[cfg(feature = "font-face-shaper")]
use smallvec::SmallVec;
#[cfg(feature = "font-face-shaper")]
use unicode_properties::{GeneralCategory, UnicodeGeneralCategory};

#[cfg(feature = "font-face-shaper")]
use crate::text::face::{Face, SDF_FONT_SIZE};
use crate::text::glyph::GlyphID;
#[cfg(feature = "font-face-shaper")]
use crate::text::glyph::{FontData, Glyph, GlyphFont};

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

/// Shaped text: its glyphs in visual order, and where each goes.
#[derive(Clone, Debug, Default, PartialEq, mln_wire::Wire)]
pub struct ShapedText {
    pub glyphs: Vec<GlyphID>,
    pub adjusts: Vec<GlyphAdjust>,
}

#[cfg(feature = "font-face-shaper")]
thread_local! {
    /// Reusable HarfRust buffer so shaping avoids per-run allocations.
    static SHAPE_BUFFER: Cell<Buffer> = Cell::new(Buffer::new());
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
type ShapePlans = HashMap<([u8; 4], ShapeDirection, Option<Language>), Arc<ShapePlan>>;

/// A font file that shapes text with HarfRust and draws its glyphs.
#[cfg(feature = "font-face-shaper")]
pub struct Shaper {
    font: GlyphFont,
    face: Face,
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
        Shaper { font, face: Face::new(data, weight, italic), plans: Mutex::new(HashMap::default()) }
    }

    /// Whether the data is a font the shaper reads.
    #[must_use]
    pub fn valid(&self) -> bool {
        self.face.is_valid()
    }

    /// The glyph the font maps `c` to, unshaped: `None` unless it has one
    /// that the shaper draws, a glyph other than `.notdef` with an outline
    /// it reads.
    #[must_use]
    pub fn glyph_of(&self, c: char) -> Option<GlyphID> {
        Some(GlyphID::with_type(self.face.glyph_of(c)?, self.font))
    }

    /// The glyph's coverage at 24 px, before the signed distance field.
    #[must_use]
    pub fn rasterize_glyph(&self, glyph: GlyphID) -> Glyph {
        self.face.rasterize_glyph(glyph)
    }

    fn plan(
        &self,
        font: &harfrust::Font,
        script: [u8; 4],
        direction: ShapeDirection,
        language: Option<&Language>,
    ) -> Arc<ShapePlan> {
        let mut plans = self.plans.lock();
        Arc::clone(plans.entry((script, direction, language.cloned())).or_insert_with(|| {
            Arc::new(ShapePlan::new(font, to_direction(direction), Some(to_script(script)), language, &[]))
        }))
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

        // No script, for a part that holds no letters yet.
        const INVALID: [u8; 4] = [0; 4];

        if text.is_empty() {
            return;
        }
        // An invalid font shapes nothing.
        let Some(font) = self.face.font() else {
            return;
        };

        let is_neutral = |script: &[u8; 4]| matches!(script, b"Zyyy" | b"Zinh" | b"Zzzz");
        let rtl = direction == ShapeDirection::RightToLeft;

        let mut text_parts: SmallVec<[TextPart; 4]> = SmallVec::new();
        if rtl {
            // A right-to-left run may hold more than one script, such as
            // Hebrew and Arabic. Each script is shaped on its own, so the
            // font applies that script's rules, such as Arabic joining.
            // Spaces, punctuation, and marks belong to the letters before
            // them, or to the first letters.
            for (idx, &ch) in text.iter().enumerate() {
                let script = unicode_script(ch);
                let part_script = if is_neutral(&script) { INVALID } else { script };
                match text_parts.last_mut() {
                    Some(last) if part_script == INVALID || last.script == script || last.script == INVALID => {
                        if last.script == INVALID {
                            last.script = part_script;
                        }
                        last.range.end = idx + 1;
                    }
                    _ => text_parts.push(TextPart { range: idx..idx + 1, script: part_script }),
                }
            }
            for text_part in &mut text_parts {
                if text_part.script == INVALID {
                    text_part.script = *b"Arab";
                }
            }
            // HarfRust returns each part's glyphs in visual order, and the
            // run's later parts lie to the left of its earlier ones.
            text_parts.reverse();
        } else {
            for (idx, &ch) in text.iter().enumerate() {
                let script = unicode_script(ch);
                match text_parts.last_mut() {
                    Some(last) if last.script == script || script == *b"Zinh" => last.range.end = idx + 1,
                    _ => text_parts.push(TextPart { range: idx..idx + 1, script }),
                }
            }
        }

        let language = language.and_then(Language::new);
        let shaper_font = ShaperFont::new(font).with_scale(SDF_FONT_SIZE * 64);

        SHAPE_BUFFER.with(|cell| {
            let mut buffer = cell.take();
            for text_part in &text_parts {
                buffer.clear();
                buffer.set_direction(to_direction(direction));
                buffer.set_script(Some(to_script(text_part.script)));
                buffer.set_language(language.clone());
                // Each character is a cluster of its own, with no pre- or
                // post-context.
                for (cluster, &c) in (0..).zip(&text[text_part.range.clone()]) {
                    buffer.push(u32::from(c), cluster);
                }

                let plan = self.plan(font, text_part.script, direction, language.as_ref());
                let options = ShapeOptions::new().plan(Some(&plan));
                // hb_shape cannot fail on a valid buffer; HarfRust only fails on
                // plan/buffer mismatches, which cannot happen here.
                if harfrust::shape(&shaper_font, &mut buffer, options).is_err() {
                    continue;
                }

                let glyph_info = buffer.glyph_infos();
                let glyph_pos = buffer.glyph_positions();
                shaped.glyphs.reserve(glyph_info.len());
                shaped.adjusts.reserve(glyph_info.len());
                for (info, pos) in glyph_info.iter().zip(glyph_pos) {
                    shaped.glyphs.push(GlyphID::with_type(info.glyph_id as u16, self.font));
                    shaped.adjusts.push(if direction == ShapeDirection::TopToBottom {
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
                    });
                }
            }
            cell.set(buffer);
        });
    }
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
}
