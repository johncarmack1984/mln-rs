use std::hash::{DefaultHasher, Hash, Hasher};
use std::ops::Range;
use std::sync::Arc;

use mln_style::collections::VecMap;
use mln_style::color::Color;
use mln_style::i18n;
use mln_style::types::VerticalAlign;

use crate::log_target;
use crate::text::font_stack::FontStack;
use crate::text::glyph::{DEFAULT_COLOR_SCALE, GlyphFont, PaletteIndices};
use crate::text::shaper::{ShapeDirection, ShapedText};

/// The index of a section of a [`TaggedString`]. A label in the device's
/// fonts takes a section for each word and each space.
pub type SectionIndex = u16;

/// Text as characters, with the index of each character's section. `text`
/// and `styles` are equally long.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StyledText {
    pub text: Vec<char>,
    pub styles: Vec<SectionIndex>,
}

/// What the text of a shaped section holds for each of its glyphs: U+FFFC
/// OBJECT REPLACEMENT CHARACTER.
pub(crate) const SHAPED_GLYPH: char = '\u{FFFC}';

pub type FontStackHash = u64;

/// A key for a font stack in the glyph maps: [`std::hash`] of its font
/// names. Every thread and worker of one build computes the same key.
#[must_use]
pub fn font_stack_hash(font_stack: &FontStack) -> FontStackHash {
    glyph_stack_hash(font_stack, None)
}

/// Individual glyphs use code points as IDs, so their atlas key also
/// distinguishes the language that can select a different local form.
#[must_use]
pub fn glyph_stack_hash(font_stack: &[String], language: Option<&str>) -> FontStackHash {
    let mut hasher = DefaultHasher::new();
    font_stack.hash(&mut hasher);
    if let Some(language) = language {
        language.hash(&mut hasher);
    }
    hasher.finish()
}

/// The style of a run of text in one font stack.
#[derive(Clone, Debug)]
pub struct SectionOptions {
    /// The section's font size, relative to the label's `text-size`.
    pub(crate) scale: f32,
    pub font_stack: FontStack,
    pub font_stack_hash: FontStackHash,
    pub font: GlyphFont,
    /// Whether the section is the last of a section of the style's
    /// `format` expression, rather than one of the runs it splits into.
    pub key_section: bool,
    pub text_color: Option<Color>,
    pub override_colors: Option<Arc<VecMap<String, Color>>>,
    pub palette: PaletteIndices,
    /// Where the section sits in a horizontal line that's taller than it.
    pub vertical_align: VerticalAlign,
    /// Target physical scale bucket (`1`, `2`, `4`, or `8`) for any color
    /// glyphs in this section.
    pub color_scale: u8,
}

impl SectionOptions {
    pub fn set_palette(&mut self, indices: PaletteIndices, colors: Option<Arc<VecMap<String, Color>>>) {
        if self.palette != indices {
            self.font_stack_hash = indices.stack(font_stack_hash(&self.font_stack));
        }
        self.palette = indices;
        self.override_colors = colors;
    }

    /// The options of a key section of text, aligned to the bottom of its
    /// line.
    #[must_use]
    pub fn new(scale: f32, font_stack: FontStack, font: GlyphFont, text_color: Option<Color>) -> Self {
        SectionOptions {
            scale,
            font_stack_hash: font_stack_hash(&font_stack),
            font_stack,
            font,
            key_section: true,
            text_color,
            override_colors: None,
            palette: PaletteIndices::default(),
            vertical_align: VerticalAlign::Bottom,
            color_scale: DEFAULT_COLOR_SCALE,
        }
    }
}

/// A section of a [`TaggedString`].
#[derive(Clone, Debug)]
pub enum Section {
    /// Characters, drawn from glyph PBFs or, until a font face shapes them,
    /// from a font file.
    Text(SectionOptions),
    /// Glyphs that a font face shaped, in visual order. The section's text
    /// holds U+FFFC OBJECT REPLACEMENT CHARACTER for each. Bidi reorders a
    /// section shaped right to left as one block, and the glyphs of one
    /// shaped top to bottom stand upright in a vertical line.
    Shaped {
        options: SectionOptions,
        shaped: Arc<ShapedText>,
        direction: ShapeDirection,
        /// Slice of `shaped.glyphs` that this section covers.
        glyph_range: Range<u32>,
        /// Slice of `TaggedString::unshaped_text` that produced `shaped`.
        /// Empty when constructed without `unshaped_text`.
        logical_range: Range<u32>,
    },
    /// An inline image.
    Image { id: String, vertical_align: VerticalAlign },
}

impl Section {
    /// The style of a section of text.
    #[must_use]
    pub fn options(&self) -> Option<&SectionOptions> {
        match self {
            Section::Text(options) | Section::Shaped { options, .. } => Some(options),
            Section::Image { .. } => None,
        }
    }

    /// The section's font size, relative to the label's `text-size`: 1 for
    /// an image.
    #[must_use]
    pub(crate) fn scale(&self) -> f32 {
        self.options().map_or(1.0, |options| options.scale)
    }

    /// Whether the section is text drawn from glyph PBFs.
    #[must_use]
    pub(crate) fn is_pbf_text(&self) -> bool {
        self.options().is_some_and(|options| options.font == GlyphFont::FontPBF)
    }

    /// Whether the section is text drawn from a font file.
    #[must_use]
    pub(crate) fn is_font_text(&self) -> bool {
        self.options().is_some_and(|options| options.font != GlyphFont::FontPBF)
    }

    /// Whether the section's glyphs were shaped top to bottom.
    #[must_use]
    pub(crate) fn is_upright(&self) -> bool {
        matches!(self, Section::Shaped { direction: ShapeDirection::TopToBottom, .. })
    }
}

/// The characters that stand for inline images: the Private Use Area of the
/// Basic Multilingual Plane, which leaves room for 6400 images in a label.
const PUA_BEGIN: char = '\u{E000}';
const PUA_END: char = '\u{F8FF}';

/// A label's text, a character at a time, with each character's section, so
/// that operations that rearrange characters, such as bidi, keep their
/// formatting.
#[derive(Clone, Debug, Default)]
pub struct TaggedString {
    styled_text: StyledText,
    sections: Vec<Section>,
    /// The character of the last image section, if any.
    image_section_id: Option<char>,
    /// The text that font faces shaped this text from, once they have.
    unshaped_text: Option<Vec<char>>,
}

impl TaggedString {
    /// `text` in one section.
    #[must_use]
    pub fn new(text: Vec<char>, options: SectionOptions) -> Self {
        let styles = vec![0; text.len()];
        TaggedString {
            styled_text: StyledText { text, styles },
            sections: vec![Section::Text(options)],
            ..Default::default()
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.styled_text.text.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.styled_text.text.is_empty()
    }

    #[must_use]
    pub fn text(&self) -> &[char] {
        &self.styled_text.text
    }

    #[must_use]
    pub fn styled_text(&self) -> &StyledText {
        &self.styled_text
    }

    #[must_use]
    pub fn sections(&self) -> &[Section] {
        &self.sections
    }

    /// The index of the section of the character at `index`. Panics when
    /// out of range.
    #[must_use]
    pub fn section_index(&self, index: usize) -> SectionIndex {
        self.styled_text.styles[index]
    }

    /// The section of the character at `index`. Panics when out of range.
    #[must_use]
    pub(crate) fn section_of(&self, index: usize) -> &Section {
        &self.sections[usize::from(self.section_index(index))]
    }

    /// Appends `text` as a section with `options`.
    pub fn add_text_section(&mut self, text: &[char], options: SectionOptions) {
        self.styled_text.text.extend_from_slice(text);
        self.push_section(Section::Text(options));
    }

    /// Appends a section of glyphs that a font face shaped, in visual order,
    /// from `logical_range` in [`Self::logical_text`] (pass `0..0` when
    /// constructed without logical text), running right to left if `rtl`.
    pub fn add_shaped_section(
        &mut self,
        shaped: &Arc<ShapedText>,
        rtl: bool,
        logical_range: Range<usize>,
        options: SectionOptions,
    ) {
        self.push_shaped_section(shaped, ShapeDirection::horizontal(rtl), logical_range, options);
    }

    /// Appends a section of glyphs that a font face shaped top to bottom from
    /// `logical_range` in [`Self::logical_text`], which stand upright in a
    /// vertical line.
    pub fn add_upright_section(
        &mut self,
        shaped: &Arc<ShapedText>,
        logical_range: Range<usize>,
        options: SectionOptions,
    ) {
        self.push_shaped_section(shaped, ShapeDirection::TopToBottom, logical_range, options);
    }

    fn push_shaped_section(
        &mut self,
        shaped: &Arc<ShapedText>,
        direction: ShapeDirection,
        logical_range: Range<usize>,
        options: SectionOptions,
    ) {
        let glyph_count = shaped.glyphs.len();
        let len = self.styled_text.text.len() + glyph_count;
        self.styled_text.text.resize(len, SHAPED_GLYPH);
        let glyph_end = u32::try_from(glyph_count).unwrap_or(u32::MAX);
        let logical_start = u32::try_from(logical_range.start).unwrap_or(u32::MAX);
        let logical_end = u32::try_from(logical_range.end).unwrap_or(u32::MAX);
        self.push_section(Section::Shaped {
            options,
            shaped: Arc::clone(shaped),
            direction,
            glyph_range: 0..glyph_end,
            logical_range: logical_start..logical_end,
        });
    }

    /// Appends an inline image. A label holds at most 6400; it logs a
    /// warning and drops any more.
    pub fn add_image_section(&mut self, image_id: &str, vertical_align: VerticalAlign) {
        let Some(next) = self.next_image_char() else {
            tracing::warn!(target: log_target::STYLE, "Exceeded maximum number of images in a label.");
            return;
        };
        self.styled_text.text.push(next);
        self.push_section(Section::Image { id: image_id.to_owned(), vertical_align });
    }

    /// Adds `section` as the section of the characters that have none yet.
    fn push_section(&mut self, section: Section) {
        let index = self.sections.len() as SectionIndex;
        self.sections.push(section);
        self.styled_text.styles.resize(self.styled_text.text.len(), index);
    }

    /// Replaces punctuation drawn from glyph PBFs with its vertical forms,
    /// where its neighbors allow.
    pub fn verticalize_punctuation(&mut self) {
        let vertical = i18n::verticalize_punctuation_str(&self.styled_text.text);
        let StyledText { text, styles } = &mut self.styled_text;
        for ((c, vertical), &style) in text.iter_mut().zip(vertical).zip(styles.iter()) {
            if self.sections[usize::from(style)].is_pbf_text() {
                *c = vertical;
            }
        }
    }

    /// Whether a character of the text stays upright in vertical writing
    /// mode. An inline image's character never does.
    #[must_use]
    pub fn allows_vertical_writing_mode(&self) -> bool {
        self.logical_text().iter().copied().any(i18n::has_upright_vertical_orientation)
    }

    /// Whether font faces shaped the text: [`Self::set_unshaped_text`].
    #[must_use]
    pub fn is_shaped(&self) -> bool {
        self.unshaped_text.is_some()
    }

    /// Marks the text as shaped by font faces from `text`, which the shaped
    /// sections no longer hold.
    pub fn set_unshaped_text(&mut self, text: Vec<char>) {
        self.unshaped_text = Some(text);
    }

    /// What the text says, as characters: the text before font faces
    /// shaped it, if they did. Labels with equal text compare equal.
    #[must_use]
    pub fn logical_text(&self) -> &[char] {
        self.unshaped_text.as_deref().unwrap_or(&self.styled_text.text)
    }

    /// Whether a section draws from a font file, which shapes it, rather
    /// than glyph PBFs.
    #[must_use]
    pub fn has_font_sections(&self) -> bool {
        self.sections.iter().any(Section::is_font_text)
    }

    fn next_image_char(&mut self) -> Option<char> {
        let next = match self.image_section_id {
            None => PUA_BEGIN,
            Some(last) => char::from_u32(u32::from(last) + 1).filter(|&next| next <= PUA_END)?,
        };
        self.image_section_id = Some(next);
        Some(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn images_take_private_use_characters_until_they_run_out() {
        let mut string = TaggedString::default();
        string.add_image_section("image_name", VerticalAlign::Bottom);
        assert_eq!(string.text(), ['\u{E000}']);
        assert!(matches!(string.section_of(0), Section::Image { id, .. } if id == "image_name"));

        let mut max_sections = TaggedString::default();
        for i in 0..6401 {
            max_sections.add_image_section(&i.to_string(), VerticalAlign::Bottom);
        }

        assert_eq!(max_sections.sections().len(), 6400);
        assert_eq!(max_sections.text()[0], '\u{E000}');
        assert_eq!(max_sections.text()[6399], '\u{F8FF}');
    }

    #[test]
    fn a_label_holds_more_than_256_sections() {
        let face = crate::text::glyph::face_type("tagged-string-sections", "font", &[(0, 0xFFFF)]);
        let mut text = TaggedString::default();
        for i in 0..300 {
            let font = if i % 2 == 0 { GlyphFont::FontPBF } else { face };
            text.add_text_section(&['a'], SectionOptions::new(1.0, vec![], font, None));
        }
        assert_eq!(text.section_index(299), 299);
        assert_eq!(text.section_of(299).options().map(|options| options.font), Some(face));
    }

    #[test]
    fn verticalizes_only_glyph_pbf_punctuation() {
        let face = crate::text::glyph::face_type("tagged-string-test", "font", &[(0, 0xFFFF)]);
        let mut string = TaggedString::default();
        string.add_text_section(&['-'], SectionOptions::new(1.0, vec![], GlyphFont::FontPBF, None));
        string.add_text_section(&['-'], SectionOptions::new(1.0, vec![], face, None));
        string.verticalize_punctuation();
        assert_eq!(string.text(), ['\u{FE32}', '-']);
    }

    #[test]
    fn font_stack_hash_tells_stacks_apart() {
        let stack = |fonts: &[&str]| fonts.iter().map(|&f| f.to_owned()).collect::<FontStack>();
        assert_eq!(font_stack_hash(&stack(&["Open Sans", "Arial"])), font_stack_hash(&stack(&["Open Sans", "Arial"])));
        assert_ne!(font_stack_hash(&stack(&["Open Sans", "Arial"])), font_stack_hash(&stack(&["Arial", "Open Sans"])));
        assert_ne!(font_stack_hash(&stack(&["a", "b"])), font_stack_hash(&stack(&["ab"])));
        assert_ne!(font_stack_hash(&stack(&["a", "b"])), font_stack_hash(&stack(&["a", "b", ""])));
    }
}
